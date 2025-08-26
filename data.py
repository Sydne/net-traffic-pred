import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.preprocessing import MinMaxScaler


class TrafficDataset(Dataset):
    """PyTorch Dataset for network traffic time series"""

    def __init__(self, x, y):
        """
        Args:
            x (np.ndarray): Input sequences (num_samples, window_size, num_nodes)
            y (np.ndarray): Target sequences (num_samples, horizon, num_nodes)
        """
        self.x = torch.from_numpy(x).float().permute(0, 2, 1).unsqueeze(-1)  # (num_samples, num_nodes, window_size, 1)
        self.y = torch.from_numpy(y).float().permute(0, 2, 1).unsqueeze(-1)  # (num_samples, num_nodes, horizon, 1)

        # Validate dimensions
        if len(self.x) != len(self.y):
            raise ValueError("Features and targets must have the same number of samples")

    def __len__(self):
        """Return total number of samples"""
        return len(self.x)

    def __getitem__(self, idx):
        """Return one sample (input sequence, target sequence)"""
        return self.x[idx], self.y[idx]


def load_and_preprocess(csv_path, upper_quantile=0.99):
    """Load data and preprocess"""
    df = pd.read_csv(csv_path)
    # Ensure time column is sorted
    df = df.sort_values('time').reset_index(drop=True)

    # Check for missing values
    if df.isnull().any().any():
        # Count missing values per column and filter those with missing
        missing_counts = df.isnull().sum()
        missing_info = missing_counts[missing_counts > 0]
        # Raise error with detailed message
        raise ValueError(
            f"Missing values found in the data. Please handle them before proceeding. "
            f"Columns with missing values and their counts are:\n{missing_info}"
        )

    # Extract features (all traffic columns)
    feature_cols = [col for col in df.columns if col != 'time']
    features = df[feature_cols].values

    features_df = pd.DataFrame(features, columns=feature_cols)

    # Step 1: Replace negative values with zero
    features_df[features_df < 0] = 0

    # Step 2: Calculate 99th percentile for each column
    upper_quantiles = features_df.quantile(upper_quantile)

    features_clipped = features_df.clip(
        lower=None,  # Don't modify lower bound (negative values already handled)
        upper=upper_quantiles,
        axis=1
    )

    # Update feature matrix
    features = features_clipped.values

    return df, features, feature_cols


def create_sequences(data, window_size, horizon=1):
    """Create time series samples (sliding window)"""
    x, y = [], []
    for i in range(len(data) - window_size - horizon + 1):
        x.append(data[i:i + window_size])
        y.append(data[i + window_size:i + window_size + horizon])
    return np.array(x), np.array(y)


def train_val_test_split(x, y, split_ratios=(0.7, 0.1, 0.2)):
    """Time-series data split (no shuffling)"""
    total = len(x)
    end1 = int(total * split_ratios[0])
    end2 = end1 + int(total * split_ratios[1])

    x_train, y_train = x[:end1], y[:end1]
    x_val, y_val = x[end1:end2], y[end1:end2]
    x_test, y_test = x[end2:], y[end2:]

    return (x_train, y_train), (x_val, y_val), (x_test, y_test)


def prepare_data(csv_path, window_size=24, horizon=1):
    # 1. Load data
    df, features, feature_cols = load_and_preprocess(csv_path)

    # 2. Data normalization (fit only on training data)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(features)

    # 3. Generate sequence data
    x, y = create_sequences(scaled_data, window_size, horizon)

    # 4. Dataset splitting
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = train_val_test_split(x, y)

    print(f"Training set shape: X_train{x_train.shape} y_train{y_train.shape}")
    print(f"Validation set shape: X_val{x_val.shape} y_val{y_val.shape}")
    print(f"Test set shape: X_test{x_test.shape} y_test{y_test.shape}")

    # Create PyTorch datasets
    train_dataset = TrafficDataset(x_train, y_train)
    val_dataset = TrafficDataset(x_val, y_val)
    test_dataset = TrafficDataset(x_test, y_test)

    return train_dataset, val_dataset, test_dataset, scaler, feature_cols
