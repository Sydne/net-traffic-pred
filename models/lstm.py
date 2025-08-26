import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, horizon, num_layers=2):
        """
        LSTM Network Traffic Prediction Model

        Args:
            input_size (int): Input feature dimension (e.g., number of metrics like traffic, latency)
            hidden_size (int): LSTM hidden layer dimension
            horizon (int): Number of future time steps to predict
            num_layers (int): Number of LSTM layers (default: 3)
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_layers = num_layers

        # LSTM layer: input features -> hidden states
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,  # Input format: (batch, seq_len, input_size)
            dropout=0.2 if num_layers > 1 else 0  # Add dropout for multi-layer
        )

        # Fully connected layer: hidden states -> multi-step prediction
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, horizon * input_dim)
        )

    def forward(self, x):
        """
        Forward pass

        Args:
            x : Input tensor of shape (batch_size, num_nodes, window_size, input_size)

        Returns:
            pred : Output tensor of shape (batch_size, num_nodes, horizon, input_size)
        """
        batch_size, num_nodes, window_size, input_size = x.shape

        # Merge batch and nodes dimensions: treat each node as independent time series
        x = x.view(batch_size * num_nodes, window_size, input_size)

        # Process temporal features with LSTM
        # lstm_out: (batch*num_nodes, window_size, hidden_size)
        lstm_out, _ = self.lstm(x)

        # Take the last timestep's hidden state (represents compressed historical information)
        last_hidden = lstm_out[:, -1, :]  # (batch*num_nodes, hidden_size)

        # Predict future steps
        pred = self.fc(last_hidden)  # (batch*num_nodes, horizon*input_size)
        pred = pred.view(batch_size, num_nodes, self.horizon)

        return pred
