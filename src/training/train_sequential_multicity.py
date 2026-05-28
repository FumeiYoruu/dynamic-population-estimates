"""Multi-city sequential temporal training for population prediction."""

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

from src.training.train_sequential import (
    SequentialTemporalModel,
    EarlyStopping,
    validate,
    plot_training_curves
)


class MultiCitySequentialDataset(Dataset):
    def __init__(self, data_paths: List[str], city_names: List[str], unified_feature_columns: List[str]):
        print(f"Loading sequential data from {len(data_paths)} cities...")

        all_features = []
        all_targets = []
        all_hexagon_ids = []
        all_city_labels = []

        for i, (data_path, city_name) in enumerate(zip(data_paths, city_names)):
            if not Path(data_path).exists():
                raise FileNotFoundError(f"Data file not found: {data_path}")

            df = pl.read_parquet(data_path, use_pyarrow=False)
            if len(df) == 0:
                raise ValueError(f"Empty dataframe for {city_name}: {data_path}")

            available_features = [col for col in unified_feature_columns if col in df.columns]
            missing_features = [col for col in unified_feature_columns if col not in df.columns]
            if missing_features:
                print(f"  {city_name}: missing {len(missing_features)} features (zero-filled)")

            if 'current_population' not in df.columns:
                raise ValueError(f"{city_name} missing 'current_population' column")
            if 'h3_cell' not in df.columns:
                raise ValueError(f"{city_name} missing 'h3_cell' column")

            city_features = np.zeros((len(df), len(unified_feature_columns)), dtype=np.float32)
            for j, feat in enumerate(unified_feature_columns):
                if feat in available_features:
                    city_features[:, j] = df[feat].to_numpy().astype(np.float32)

            city_targets = df['current_population'].to_numpy().astype(np.float32)
            city_hexagons = df['h3_cell'].to_numpy()
            num_samples = len(df)
            del df

            city_labels = np.full(num_samples, i, dtype=np.int32)
            all_features.append(city_features)
            all_targets.append(city_targets)
            all_hexagon_ids.append(city_hexagons)
            all_city_labels.append(city_labels)
            print(f"  {city_name}: {num_samples:,} samples")

        if len(all_features) == 0:
            raise ValueError("No data loaded from any city.")

        self.features = np.concatenate(all_features, axis=0)
        self.targets = np.concatenate(all_targets, axis=0)
        self.hexagon_ids = np.concatenate(all_hexagon_ids, axis=0)
        self.city_labels = np.concatenate(all_city_labels, axis=0)
        self.city_names = city_names
        self.feature_names = unified_feature_columns
        print(f"  Total: {len(self.features):,} samples, features={self.features.shape[1]}")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.features[idx]), torch.tensor(self.targets[idx])


def load_multi_city_sequential_data(
    data_dirs: List[str],
    city_names: List[str],
    batch_size: int = 64,
    num_workers: int = 0
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    assert len(data_dirs) == len(city_names), "Must provide same number of data_dirs and city_names"

    all_feature_sets = []
    for data_dir, _ in zip(data_dirs, city_names):
        feature_file = Path(data_dir) / 'sequential_feature_names.txt'
        if not feature_file.exists():
            raise FileNotFoundError(f"Feature file not found: {feature_file}")
        with open(feature_file, 'r') as f:
            all_feature_sets.append(set(line.strip() for line in f.readlines()))

    unified_features = sorted(set.union(*all_feature_sets))
    print(f"Loading {len(data_dirs)} cities: {len(unified_features)} unified features")

    train_paths = [str(Path(d) / 'sequential_train_data.parquet') for d in data_dirs]
    val_paths = [str(Path(d) / 'sequential_val_data.parquet') for d in data_dirs]
    test_paths = [str(Path(d) / 'sequential_test_data.parquet') for d in data_dirs]

    train_dataset = MultiCitySequentialDataset(train_paths, city_names, unified_features)
    val_dataset = MultiCitySequentialDataset(val_paths, city_names, unified_features)
    test_dataset = MultiCitySequentialDataset(test_paths, city_names, unified_features)

    use_persistent = num_workers > 0
    use_pin_memory = torch.cuda.is_available() and num_workers > 0

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=use_pin_memory, persistent_workers=use_persistent,
                              prefetch_factor=2 if num_workers > 0 else None)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=use_pin_memory, persistent_workers=use_persistent,
                            prefetch_factor=2 if num_workers > 0 else None)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=use_pin_memory, persistent_workers=use_persistent,
                             prefetch_factor=2 if num_workers > 0 else None)

    return train_loader, val_loader, test_loader, unified_features


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    num_epochs: int = 100,
    learning_rate: float = 0.001,
    patience: int = 15,
    output_dir: str = 'models/sequential',
    model_name: str = 'sequential_multicity_model',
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
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)
    criterion = nn.MSELoss()
    early_stopping = EarlyStopping(patience=patience)

    history = {'train_loss': [], 'val_loss': [], 'val_mae': [], 'val_rmse': [], 'val_r2': [], 'learning_rates': []}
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
            torch.save({'epoch': epoch, 'model_state_dict': model_to_save.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(), 'val_loss': val_loss,
                        'val_metrics': val_metrics}, output_path / f'{model_name}_best.pth')

        if early_stopping(val_loss):
            print(f"Early stopping after {epoch+1} epochs")
            break

    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({'epoch': num_epochs, 'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'history': history},
               output_path / f'{model_name}_final.pth')

    history_serializable = {k: [float(x) for x in v] for k, v in history.items()}
    with open(output_path / f'{model_name}_history.json', 'w') as f:
        json.dump(history_serializable, f, indent=2)

    plot_training_curves(history, output_path / f'{model_name}_training_curves.png')
    print(f"Training complete, best val_loss={best_val_loss:.6f}, saved to {output_path}/")
    return history


def main():
    parser = argparse.ArgumentParser(description='Train sequential temporal population model on multiple cities')
    parser.add_argument('--data_dirs', type=str, nargs='+', required=True)
    parser.add_argument('--city_names', type=str, nargs='+', required=True)
    parser.add_argument('--output_dir', type=str, default='models')
    parser.add_argument('--model_name', type=str, default='sequential_multicity_model')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[1024, 512, 256, 128, 64])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--multi_gpu', action='store_true')
    parser.add_argument('--gpu_ids', type=int, nargs='+', default=None)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--auto_scale_hidden_dims', action='store_true', default=True)

    args = parser.parse_args()

    if len(args.data_dirs) != len(args.city_names):
        raise ValueError(f"Number of data_dirs ({len(args.data_dirs)}) must match city_names ({len(args.city_names)})")

    cities_str = "_".join(args.city_names)
    experiment_name = args.experiment_name or f"sequential_multicity_{cities_str}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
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

    print(f"Experiment: {experiment_name}, cities={args.city_names}, device={device}")

    train_loader, val_loader, test_loader, feature_columns = load_multi_city_sequential_data(
        args.data_dirs, args.city_names, batch_size=args.batch_size, num_workers=args.num_workers
    )

    input_dim = len(feature_columns)
    hidden_dims = args.hidden_dims
    if args.auto_scale_hidden_dims:
        from src.training.adaptive_architecture import compute_adaptive_hidden_dims
        hidden_dims = compute_adaptive_hidden_dims(input_dim)
        print(f"Adaptive hidden dims: {hidden_dims}")

    model = SequentialTemporalModel(input_dim=input_dim, hidden_dims=hidden_dims, dropout_rate=args.dropout)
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
        'training_config': {'cities': args.city_names, 'data_dirs': args.data_dirs, 'num_features': len(feature_columns),
                            'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': args.lr,
                            'patience': args.patience}
    }

    with open(Path(experiment_output_dir) / f'{args.model_name}_test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)

    with open(Path(experiment_output_dir) / 'unified_feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_columns))

    print(f"Outputs saved to {experiment_output_dir}/")


if __name__ == '__main__':
    main()
