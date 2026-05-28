"""Sequential temporal training script for single-output population prediction."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import polars as pl
import numpy as np
import json
import argparse
from pathlib import Path
from typing import Tuple, Dict, List, Optional
from datetime import datetime
import matplotlib.pyplot as plt


class SequentialHexagonDataset(Dataset):
    def __init__(self, data_path: str):
        print(f"Loading data from {data_path}...")
        df = pl.read_parquet(data_path)

        # Extract features
        feature_names_file = Path(data_path).parent / 'sequential_feature_names.txt'
        with open(feature_names_file, 'r') as f:
            self.feature_names = [line.strip() for line in f.readlines()]

        self.features = df.select(self.feature_names).to_numpy().astype(np.float32)
        self.targets = df['current_population'].to_numpy().astype(np.float32)
        self.hexagon_ids = df['h3_cell'].to_numpy()

        print(f"  Loaded {len(self.features):,} samples, features={self.features.shape}")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.features[idx]),
            torch.tensor(self.targets[idx])
        )


class SequentialTemporalModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [256, 128, 64],
        dropout_rate: float = 0.2
    ):
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)

    def get_model_summary(self) -> str:
        total_params = sum(p.numel() for p in self.parameters())
        return f"SequentialTemporalModel: in={self.input_dim}, hidden={self.hidden_dims}, out=1, params={total_params:,}"


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-6):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

        return self.should_stop


def validate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for features, targets in data_loader:
            features = features.to(device)
            targets = targets.to(device)

            outputs = model(features)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * len(features)
            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

    avg_loss = total_loss / len(data_loader.dataset)

    all_preds = np.concatenate(all_preds)
    all_targets = np.concatenate(all_targets)

    mae = np.mean(np.abs(all_preds - all_targets))
    rmse = np.sqrt(np.mean((all_preds - all_targets) ** 2))
    median_ae = np.median(np.abs(all_preds - all_targets))

    epsilon = 1e-8
    mape = np.mean(np.abs((all_targets - all_preds) / (all_targets + epsilon))) * 100

    ss_res = np.sum((all_targets - all_preds) ** 2)
    ss_tot = np.sum((all_targets - np.mean(all_targets)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + epsilon))

    metrics = {
        'mae': mae,
        'rmse': rmse,
        'median_ae': median_ae,
        'mape': mape,
        'r2': r2
    }

    return avg_loss, metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    patience: int = 15,
    output_dir: str = 'models/sequential',
    model_name: str = 'sequential_model',
    use_data_parallel: bool = False,
    gpu_device_ids: Optional[List[int]] = None
) -> Dict:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if use_data_parallel and torch.cuda.device_count() > 1:
        if gpu_device_ids is not None:
            model = nn.DataParallel(model, device_ids=gpu_device_ids)
        else:
            model = nn.DataParallel(model)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=patience)

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_mae': [],
        'val_rmse': [],
        'val_r2': [],
        'learning_rates': []
    }

    best_val_loss = float('inf')

    for epoch in range(num_epochs):
        model.train()
        train_loss = 0.0

        for features, targets in train_loader:
            features = features.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            outputs = model(features)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(features)

        avg_train_loss = train_loss / len(train_loader.dataset)
        val_loss, val_metrics = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)

        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_metrics['mae'])
        history['val_rmse'].append(val_metrics['rmse'])
        history['val_r2'].append(val_metrics['r2'])
        history['learning_rates'].append(optimizer.param_groups[0]['lr'])

        print(f"Epoch {epoch+1}/{num_epochs} train={avg_train_loss:.6f} val={val_loss:.6f} mae={val_metrics['mae']:.6f} r2={val_metrics['r2']:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics
            }, output_path / f'{model_name}_best.pth')

        if early_stopping(val_loss):
            print(f"Early stopping after {epoch+1} epochs")
            break

    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'history': history
    }, output_path / f'{model_name}_final.pth')

    history_serializable = {
        'train_loss': [float(x) for x in history['train_loss']],
        'val_loss': [float(x) for x in history['val_loss']],
        'val_mae': [float(x) for x in history['val_mae']],
        'val_rmse': [float(x) for x in history['val_rmse']],
        'val_r2': [float(x) for x in history['val_r2']],
        'learning_rates': [float(x) for x in history['learning_rates']]
    }
    with open(output_path / f'{model_name}_history.json', 'w') as f:
        json.dump(history_serializable, f, indent=2)

    plot_training_curves(history, output_path / f'{model_name}_training_curves.png')
    print(f"Training complete, best val_loss={best_val_loss:.6f}, saved to {output_path}/")
    return history


def plot_training_curves(history: Dict, save_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Val')
    axes[0, 0].set_title('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True)

    axes[0, 1].plot(history['val_mae'], color='green')
    axes[0, 1].set_title('Val MAE'); axes[0, 1].grid(True)

    axes[1, 0].plot(history['val_rmse'], color='red')
    axes[1, 0].set_title('Val RMSE'); axes[1, 0].grid(True)

    axes[1, 1].plot(history['val_r2'], color='purple')
    axes[1, 1].set_title('Val R2'); axes[1, 1].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Train sequential temporal population model')
    parser.add_argument('--data_dir', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='models')
    parser.add_argument('--model_name', type=str, default='sequential_model')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[256, 128, 64])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--multi_gpu', action='store_true')
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=None)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--experiment_name', type=str, default=None)

    args = parser.parse_args()

    experiment_name = args.experiment_name or f"sequential_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    experiment_output_dir = str(Path(args.output_dir) / experiment_name)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    use_data_parallel = False
    gpu_device_ids = None
    if args.gpu_ids is not None and device.type == 'cuda':
        gpu_device_ids = args.gpu_ids
        use_data_parallel = len(args.gpu_ids) > 1
    elif args.multi_gpu and device.type == 'cuda':
        use_data_parallel = torch.cuda.device_count() > 1

    print(f"Experiment: {experiment_name}, device={device}")

    data_path = Path(args.data_dir)
    train_dataset = SequentialHexagonDataset(str(data_path / 'sequential_train_data.parquet'))
    val_dataset = SequentialHexagonDataset(str(data_path / 'sequential_val_data.parquet'))
    test_dataset = SequentialHexagonDataset(str(data_path / 'sequential_test_data.parquet'))

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=pin)

    input_dim = len(train_dataset.feature_names)
    model = SequentialTemporalModel(input_dim=input_dim, hidden_dims=args.hidden_dims, dropout_rate=args.dropout)
    model = model.to(device)
    print(model.get_model_summary())

    history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader, device=device,
        num_epochs=args.epochs, learning_rate=args.lr, patience=args.patience,
        output_dir=experiment_output_dir, model_name=args.model_name,
        use_data_parallel=use_data_parallel, gpu_device_ids=gpu_device_ids
    )

    best_model_path = Path(experiment_output_dir) / f'{args.model_name}_best.pth'
    checkpoint = torch.load(best_model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    criterion = nn.MSELoss()
    test_loss, test_metrics = validate(model, test_loader, criterion, device)
    print(f"Test: loss={test_loss:.6f} mae={test_metrics['mae']:.6f} rmse={test_metrics['rmse']:.6f} r2={test_metrics['r2']:.6f}")

    test_results = {
        'test_loss': float(test_loss),
        'test_metrics': {k: float(v) for k, v in test_metrics.items()},
        'model_config': {'input_dim': input_dim, 'hidden_dims': args.hidden_dims, 'dropout_rate': args.dropout},
        'training_config': {'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': args.lr,
                            'patience': args.patience}
    }

    with open(Path(experiment_output_dir) / f'{args.model_name}_test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)
    print(f"Outputs saved to {experiment_output_dir}/")


if __name__ == '__main__':
    main()
