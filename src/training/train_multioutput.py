"""Training script for multi-output neural network model."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import polars as pl
import numpy as np
import json
import argparse
from pathlib import Path
from typing import Tuple, Dict, List, Union
import time
from datetime import datetime

from src.training.multioutput_model import create_model, EarlyStopping


class HexagonDataset(Dataset):
    def __init__(self, data_path: Union[str, Path], feature_columns: List[str], target_columns: List[str], target_scale: float = 1.0):
        print(f"Loading data from {data_path}...")
        df = pl.read_parquet(data_path)

        # Extract features and targets as numpy arrays
        self.features = df.select(feature_columns).to_numpy().astype(np.float32)
        self.targets = df.select(target_columns).to_numpy().astype(np.float32)
        self.hexagon_ids = df['h3_cell'].to_numpy()
        self.target_scale = target_scale

        # Apply target scaling
        if target_scale != 1.0:
            self.targets = self.targets * target_scale

        print(f"  Loaded {len(self.features)} hexagons, features={self.features.shape}, targets={self.targets.shape}")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            torch.from_numpy(self.features[idx]),
            torch.from_numpy(self.targets[idx])
        )


def load_data(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 0,
    target_scale: float = 1.0,
    target_type: str = 'all'
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], List[str]]:
    data_path = Path(data_dir)

    # Load feature and target names
    with open(data_path / 'multioutput_feature_names.txt', 'r') as f:
        feature_columns = [line.strip() for line in f.readlines()]

    # Check if we have separate ratio/total target files or combined file
    ratio_file = data_path / 'multioutput_target_names_ratio.txt'
    total_file = data_path / 'multioutput_target_names_total.txt'
    combined_file = data_path / 'multioutput_target_names.txt'

    target_columns = []

    if ratio_file.exists() or total_file.exists():
        if ratio_file.exists():
            with open(ratio_file, 'r') as f:
                ratio_targets = [line.strip() for line in f.readlines()]
            target_columns.extend(ratio_targets)

        if total_file.exists():
            with open(total_file, 'r') as f:
                total_targets = [line.strip() for line in f.readlines()]
            target_columns.extend(total_targets)

    elif combined_file.exists():
        with open(combined_file, 'r') as f:
            target_columns = [line.strip() for line in f.readlines()]

    else:
        raise FileNotFoundError(
            f"No target name files found in {data_path}. Expected either:\n"
            f"  - multioutput_target_names_ratio.txt and/or multioutput_target_names_total.txt\n"
            f"  - multioutput_target_names.txt"
        )

    ratio_count = sum(1 for t in target_columns if '_ratio' in t)
    total_count = sum(1 for t in target_columns if '_total' in t)

    if ratio_count > 0 and total_count > 0:
        if target_type == 'ratio':
            target_columns = [t for t in target_columns if '_ratio' in t]
        elif target_type == 'total':
            target_columns = [t for t in target_columns if '_total' in t]

    print(f"Loading data from {data_dir}: {len(feature_columns)} features, {len(target_columns)} targets")

    # Create datasets
    train_dataset = HexagonDataset(
        data_path / 'multioutput_train_data.parquet',
        feature_columns,
        target_columns,
        target_scale
    )

    val_dataset = HexagonDataset(
        data_path / 'multioutput_val_data.parquet',
        feature_columns,
        target_columns,
        target_scale
    )

    test_dataset = HexagonDataset(
        data_path / 'multioutput_test_data.parquet',
        feature_columns,
        target_columns,
        target_scale
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True if torch.cuda.is_available() else False
    )

    return train_loader, val_loader, test_loader, feature_columns, target_columns


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = len(train_loader)

    for batch_idx, (features, targets) in enumerate(train_loader):
        features = features.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(features)
        loss = criterion(outputs, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / num_batches
    return avg_loss


def validate(
    model: nn.Module,
    val_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    target_scale: float = 1.0,
) -> Tuple[float, Dict[str, float]]:
    model.eval()
    total_loss = 0.0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for features, targets in val_loader:
            features = features.to(device)
            targets = targets.to(device)

            outputs = model(features)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            all_predictions.append((outputs / target_scale).cpu().numpy())
            all_targets.append((targets / target_scale).cpu().numpy())

    avg_loss = total_loss / len(val_loader)

    all_predictions = np.concatenate(all_predictions, axis=0)
    all_targets = np.concatenate(all_targets, axis=0)

    mae = np.mean(np.abs(all_predictions - all_targets))
    rmse = np.sqrt(np.mean((all_predictions - all_targets) ** 2))
    median_ae = np.median(np.abs(all_predictions - all_targets))

    non_zero_mask = all_targets != 0
    if non_zero_mask.any():
        mape = np.mean(np.abs((all_targets[non_zero_mask] - all_predictions[non_zero_mask]) / all_targets[non_zero_mask])) * 100
    else:
        mape = 0.0

    flat_targets = all_targets.flatten()
    flat_predictions = all_predictions.flatten()

    ss_res = np.sum((flat_targets - flat_predictions) ** 2)
    ss_tot = np.sum((flat_targets - np.mean(flat_targets)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

    metrics = {
        'loss': avg_loss,
        'mae': mae,
        'rmse': rmse,
        'median_ae': median_ae,
        'mape': mape,
        'r2': r2,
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
    output_dir: str = 'models',
    model_name: str = 'multioutput_model',
    target_scale: float = 1.0,
) -> Dict[str, List[float]]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    early_stopping = EarlyStopping(patience=patience, mode='min')

    history = {
        'train_loss': [],
        'val_loss': [],
        'val_mae': [],
        'val_rmse': [],
        'val_median_ae': [],
        'val_mape': [],
        'val_r2': [],
        'learning_rate': []
    }

    best_val_loss = float('inf')
    print(f"Training: device={device}, epochs={num_epochs}, lr={learning_rate}, batch_size={train_loader.batch_size}, train={len(train_loader.dataset)}, val={len(val_loader.dataset)}")

    start_time = time.time()

    for epoch in range(1, num_epochs + 1):
        epoch_start_time = time.time()

        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)
        val_loss, val_metrics = validate(model, val_loader, criterion, device, target_scale)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_mae'].append(val_metrics['mae'])
        history['val_rmse'].append(val_metrics['rmse'])
        history['val_median_ae'].append(val_metrics['median_ae'])
        history['val_mape'].append(val_metrics['mape'])
        history['val_r2'].append(val_metrics['r2'])
        history['learning_rate'].append(current_lr)

        epoch_time = time.time() - epoch_start_time
        print(f"Epoch {epoch}/{num_epochs} ({epoch_time:.1f}s) train={train_loss:.6f} val={val_loss:.6f} mae={val_metrics['mae']:.6f} r2={val_metrics['r2']:.4f} lr={current_lr:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_path = output_path / f'{model_name}_best.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_metrics': val_metrics,
                'target_scale': target_scale
            }, best_model_path)

        if early_stopping(val_loss):
            print(f"Early stopping after {epoch} epochs")
            break

    total_time = time.time() - start_time
    print(f"Training complete: {total_time:.0f}s, best val_loss={best_val_loss:.6f}")

    history_serializable = {
        key: [float(val) if isinstance(val, (np.floating, np.integer)) else val for val in values]
        for key, values in history.items()
    }
    with open(output_path / f'{model_name}_history.json', 'w') as f:
        json.dump(history_serializable, f, indent=2)

    return history


def main():
    parser = argparse.ArgumentParser(description='Train multi-output neural network model')
    parser.add_argument('--data_dir', type=str, default='multioutput_nn_data')
    parser.add_argument('--output_dir', type=str, default='models')
    parser.add_argument('--model_name', type=str, default='multioutput_population_model')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512, 256, 128])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--target_scale', type=float, default=1000.0)
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--target_type', type=str, default='all', choices=['all', 'ratio', 'total'])

    args = parser.parse_args()

    experiment_name = args.experiment_name or f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    experiment_output_dir = str(Path(args.output_dir) / experiment_name)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print(f"Experiment: {experiment_name}, device={device}")

    train_loader, val_loader, test_loader, feature_columns, target_columns = load_data(
        args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        target_scale=args.target_scale,
        target_type=args.target_type
    )

    input_dim = len(feature_columns)
    model_config = {
        'hidden_dims': args.hidden_dims,
        'dropout_rate': args.dropout,
        'output_dim': len(target_columns)
    }

    model = create_model(input_dim, model_config)
    model = model.to(device)
    print(model.get_model_summary())

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        patience=args.patience,
        output_dir=experiment_output_dir,
        model_name=args.model_name,
        target_scale=args.target_scale,
    )

    best_model_path = Path(experiment_output_dir) / f'{args.model_name}_best.pth'
    checkpoint = torch.load(best_model_path, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    criterion = nn.MSELoss()
    test_loss, test_metrics = validate(model, test_loader, criterion, device, args.target_scale)

    print(f"Test: loss={test_loss:.6f} mae={test_metrics['mae']:.6f} rmse={test_metrics['rmse']:.6f} r2={test_metrics['r2']:.6f}")
    test_results = {
        'test_loss': float(test_loss),
        'test_mae': float(test_metrics['mae']),
        'test_rmse': float(test_metrics['rmse']),
        'test_median_ae': float(test_metrics['median_ae']),
        'test_mape': float(test_metrics['mape']),
        'test_r2': float(test_metrics['r2']),
        'model_config': model_config,
        'training_config': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'learning_rate': args.lr,
            'patience': args.patience,
            'target_scale': args.target_scale,
            'target_type': args.target_type
        }
    }

    with open(Path(experiment_output_dir) / f'{args.model_name}_test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)
    print(f"Outputs saved to {experiment_output_dir}/")


if __name__ == '__main__':
    main()
