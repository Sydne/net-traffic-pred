import torch.nn as nn


class CNNLSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, horizon, num_layers=2):
        """
        Enhanced CNN-LSTM network for traffic flow prediction

        Args:
            input_dim (int): Input feature dimension (e.g., traffic flow value)
            hidden_dim (int): LSTM hidden layer dimension
            horizon (int): Number of future time steps to predict
            num_layers (int): Number of LSTM layers (default: 2)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_layers = num_layers

        # Spatial feature extraction module (processing 12x12 matrix)
        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),  # Preserve spatial dimensions
            nn.ReLU(),
            # nn.MaxPool2d(2),  # Downsample to 6x6

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            # nn.MaxPool2d(2),  # Downsample to 3x3

            # nn.Flatten(),
            # nn.Linear(32 * 12 * 12, 64),  # Final spatial feature dimension
            # nn.ReLU()
        )

        # Temporal modeling module
        self.lstm = nn.LSTM(
            input_size=32,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        # Prediction output module
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, horizon * input_dim)
        )


    def forward(self, x):
        """
        Forward propagation

        Args:
            x : Input tensor (batch_size, 144, window_size, 1)

        Returns:
            pred : Output tensor (batch_size, 144, horizon)
        """
        batch_size, num_nodes, window_size, _ = x.shape

        # Convert node data to spatial matrix
        x = x.view(batch_size, 12, 12, window_size, 1)  # [B, 12, 12, W, 1]
        x = x.permute(0, 3, 4, 1, 2)  # [B, W, 1, 12, 12]
        x = x.reshape(batch_size * window_size, 1, 12, 12)  # [B*W, 1, 12, 12]

        # Spatial feature extraction
        conv_out = self.conv(x)  # [B*W, 32, 12, 12]
        conv_out = conv_out.view(batch_size, window_size, 32, 12, 12)  # [B, W, 32, 12, 12]
        conv_out = conv_out.reshape(batch_size, window_size, 32, num_nodes)  # [B, W, 32, N]
        conv_out = conv_out.permute(0, 3, 1, 2).reshape(batch_size * num_nodes, window_size, 32)  # [B*N, W, 32]

        # Temporal modeling
        lstm_out, _ = self.lstm(conv_out)  # [B*N, W, hidden_dim]
        last_hidden = lstm_out[:, -1, :]  # [B*N, hidden_dim]

        # Generate prediction
        pred = self.fc(last_hidden)  # [B*N, horizon]
        pred = pred.view(batch_size, num_nodes, self.horizon)  # [B, N, H]

        return pred
