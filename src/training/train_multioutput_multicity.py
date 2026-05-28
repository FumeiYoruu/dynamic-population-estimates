"""Multi-city training for multi-output neural network model."""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import polars as pl
import numpy as np
import json
import argparse
import joblib
from pathlib import Path
from typing import Tuple, Dict, List, Optional
import time
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

from src.training.multioutput_model import create_model, EarlyStopping


class MultiCityHexagonDataset(Dataset):
    def __init__(
        self,
        data_paths: List[str],
        city_names: List[str],
        unified_feature_columns: List[str],
        target_columns: List[str],
        target_scale: float = 1.0,
        feature_scaler: Optional['StandardScaler'] = None,
    ):
        print(f"Loading data from {len(data_paths)} cities...")

        all_features = []
        all_targets = []
        all_hexagon_ids = []
        all_city_labels = []

        for i, (data_path, city_name) in enumerate(zip(data_paths, city_names)):
            if not Path(data_path).exists():
                raise FileNotFoundError(f"Data file not found: {data_path}")

            df = pl.read_parquet(data_path)
            if len(df) == 0:
                raise ValueError(f"Empty dataframe for {city_name}: {data_path}")

            available_features = [col for col in unified_feature_columns if col in df.columns]
            missing_features = [col for col in unified_feature_columns if col not in df.columns]
            if missing_features:
                print(f"  {city_name}: missing {len(missing_features)} features (zero-filled)")

            missing_targets = [col for col in target_columns if col not in df.columns]
            if missing_targets:
                raise ValueError(f"{city_name} missing {len(missing_targets)} target columns")

            city_features = np.zeros((len(df), len(unified_feature_columns)), dtype=np.float32)
            for j, feat in enumerate(unified_feature_columns):
                if feat in available_features:
                    city_features[:, j] = df[feat].to_numpy().astype(np.float32)

            city_targets = df.select(target_columns).to_numpy().astype(np.float32)
            if target_scale != 1.0:
                city_targets = city_targets * target_scale
            if 'h3_cell' not in df.columns:
                raise ValueError(f"{city_name} missing 'h3_cell' column")
            city_hexagons = df['h3_cell'].to_numpy()
            city_labels = np.full(len(df), i, dtype=np.int32)

            all_features.append(city_features)
            all_targets.append(city_targets)
            all_hexagon_ids.append(city_hexagons)
            all_city_labels.append(city_labels)
            print(f"  {city_name}: {len(df)} hexagons")

        if len(all_features) == 0:
            raise ValueError("No data loaded from any city.")

        self.features = np.concatenate(all_features, axis=0)
        self.targets = np.concatenate(all_targets, axis=0)
        self.hexagon_ids = np.concatenate(all_hexagon_ids, axis=0)
        self.city_labels = np.concatenate(all_city_labels, axis=0)
        self.target_scale = target_scale
        self.city_names = city_names

        if feature_scaler is not None:
            self.features = feature_scaler.transform(self.features)

        print(f"  Total: {len(self.features):,} hexagons, features={self.features.shape[1]}, targets={self.targets.shape[1]}")

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.features[idx]), torch.from_numpy(self.targets[idx])


def load_multi_city_data(
    data_dirs: List[str],
    city_names: List[str],
    batch_size: int = 32,
    num_workers: int = 0,
    target_scale: float = 1.0,
    target_type: str = 'all',
    normalize_features: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, List[str], List[str], Optional['StandardScaler']]:
    assert len(data_dirs) == len(city_names), "Must provide same number of data_dirs and city_names"

    all_feature_sets = []
    all_target_sets = []

    for data_dir, _ in zip(data_dirs, city_names):
        data_path = Path(data_dir)

        with open(data_path / 'multioutput_feature_names.txt', 'r') as f:
            features = set(line.strip() for line in f.readlines())
            all_feature_sets.append(features)

        ratio_file = data_path / 'multioutput_target_names_ratio.txt'
        total_file = data_path / 'multioutput_target_names_total.txt'
        combined_file = data_path / 'multioutput_target_names.txt'

        targets = set()
        if ratio_file.exists():
            with open(ratio_file, 'r') as f:
                targets.update(line.strip() for line in f.readlines())
        if total_file.exists():
            with open(total_file, 'r') as f:
                targets.update(line.strip() for line in f.readlines())
        if combined_file.exists() and not targets:
            with open(combined_file, 'r') as f:
                targets.update(line.strip() for line in f.readlines())
        all_target_sets.append(targets)

    unified_features = sorted(set.union(*all_feature_sets))
    common_targets = sorted(set.intersection(*all_target_sets))
    target_columns = common_targets

    ratio_count = sum(1 for t in target_columns if '_ratio' in t)
    total_count = sum(1 for t in target_columns if '_total' in t)
    if ratio_count > 0 and total_count > 0:
        if target_type == 'ratio':
            target_columns = [t for t in target_columns if '_ratio' in t]
        elif target_type == 'total':
            target_columns = [t for t in target_columns if '_total' in t]

    print(f"Loading {len(data_dirs)} cities: {len(unified_features)} features, {len(target_columns)} targets")

    train_paths = [str(Path(d) / 'multioutput_train_data.parquet') for d in data_dirs]
    val_paths = [str(Path(d) / 'multioutput_val_data.parquet') for d in data_dirs]
    test_paths = [str(Path(d) / 'multioutput_test_data.parquet') for d in data_dirs]

    train_dataset = MultiCityHexagonDataset(train_paths, city_names, unified_features, target_columns, target_scale,
                                             feature_scaler=None)

    if normalize_features:
        feature_scaler = StandardScaler()
        feature_scaler.fit(train_dataset.features)
        train_dataset.features = feature_scaler.transform(train_dataset.features)
    else:
        feature_scaler = None

    val_dataset = MultiCityHexagonDataset(val_paths, city_names, unified_features, target_columns, target_scale,
                                           feature_scaler=feature_scaler)
    test_dataset = MultiCityHexagonDataset(test_paths, city_names, unified_features, target_columns, target_scale,
                                            feature_scaler=feature_scaler)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    return train_loader, val_loader, test_loader, unified_features, target_columns, feature_scaler


def main():
    parser = argparse.ArgumentParser(description='Train multi-output neural network model on multiple cities')
    parser.add_argument('--data_dirs', type=str, nargs='+', required=True)
    parser.add_argument('--city_names', type=str, nargs='+', required=True)
    parser.add_argument('--output_dir', type=str, default='models')
    parser.add_argument('--model_name', type=str, default='multioutput_multicity_model')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512, 256, 128])
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cuda', 'cpu'])
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--target_scale', type=float, default=1.0)
    parser.add_argument('--normalize_features', action='store_true', default=False)
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--target_type', type=str, default='all', choices=['all', 'ratio', 'total'])
    parser.add_argument('--auto_scale_hidden_dims', action='store_true', default=True)

    args = parser.parse_args()

    if len(args.data_dirs) != len(args.city_names):
        raise ValueError(f"Number of data_dirs ({len(args.data_dirs)}) must match city_names ({len(args.city_names)})")

    cities_str = "_".join(args.city_names)
    experiment_name = args.experiment_name or f"multicity_{cities_str}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    experiment_output_dir = str(Path(args.output_dir) / experiment_name)

    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)

    print(f"Experiment: {experiment_name}, cities={args.city_names}, device={device}")

    train_loader, val_loader, test_loader, feature_columns, target_columns, feature_scaler = load_multi_city_data(
        args.data_dirs, args.city_names, batch_size=args.batch_size, num_workers=args.num_workers,
        target_scale=args.target_scale, target_type=args.target_type,
        normalize_features=args.normalize_features,
    )

    input_dim = len(feature_columns)
    hidden_dims = args.hidden_dims
    if args.auto_scale_hidden_dims:
        from src.training.adaptive_architecture import compute_adaptive_hidden_dims
        hidden_dims = compute_adaptive_hidden_dims(input_dim)
        print(f"Adaptive hidden dims: {hidden_dims}")

    model_config = {'hidden_dims': hidden_dims, 'dropout_rate': args.dropout, 'output_dim': len(target_columns)}

    model = create_model(input_dim, model_config)
    model = model.to(device)
    print(model.get_model_summary())

    from src.training.train_multioutput import train_model, validate

    history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader, device=device,
        num_epochs=args.epochs, learning_rate=args.lr, patience=args.patience,
        output_dir=experiment_output_dir, model_name=args.model_name,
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
            'cities': args.city_names, 'data_dirs': args.data_dirs,
            'num_features': len(feature_columns), 'num_targets': len(target_columns),
            'epochs': args.epochs, 'batch_size': args.batch_size, 'learning_rate': args.lr,
            'patience': args.patience, 'target_scale': args.target_scale,
            'target_type': args.target_type
        },
    }

    with open(Path(experiment_output_dir) / f'{args.model_name}_test_results.json', 'w') as f:
        json.dump(test_results, f, indent=2)

    with open(Path(experiment_output_dir) / 'unified_feature_names.txt', 'w') as f:
        f.write('\n'.join(feature_columns))

    if feature_scaler is not None:
        joblib.dump(feature_scaler, Path(experiment_output_dir) / 'feature_scaler.pkl')

    print(f"Outputs saved to {experiment_output_dir}/")


if __name__ == '__main__':
    main()
