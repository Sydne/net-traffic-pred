import torch
import torch.nn as nn


class ConvLSTMModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, kernel_size=(3, 3), num_layers=2, horizon=12):
        """ConvLSTM-TM model implementation

        Args:
            input_dim: Number of input channels (1 for grayscale images)
            hidden_dim: ConvLSTM hidden layer dimension
            kernel_size: Convolution kernel size
            num_layers: Number of ConvLSTM layers (2 encoder layers + 2 decoder layers)
            horizon: Output sequence length (L=10)
        """
        super(ConvLSTMModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon

        # Encoder part (two ConvLSTM layers)
        self.encoder = nn.ModuleList([
            ConvLSTMCell(input_dim if i == 0 else hidden_dim,
                         hidden_dim,
                         kernel_size,
                         padding=(kernel_size[0] // 2, kernel_size[1] // 2))
            for i in range(num_layers)
        ])

        # Decoder part (two ConvLSTM layers)
        self.decoder = nn.ModuleList([
            ConvLSTMCell(hidden_dim,
                         hidden_dim,
                         kernel_size,
                         padding=(kernel_size[0] // 2, kernel_size[1] // 2)
                         ) for _ in range(num_layers)
        ])

        # 3D-CNN output layer (used in the paper to generate predicted frames)
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels=hidden_dim,
                      out_channels=1,  # Output single channel
                      kernel_size=(1, 3, 3),  # Temporal dim=1, spatial 3x3
                      padding=(0, 1, 1)),
            nn.Sigmoid()  # Constrain output to [0,1]
        )

    def forward(self, x):
        """Input shape: (batch, seq_len, C, H, W)"""
        batch_size, num_nodes, window_size, _ = x.shape

        # === Input preprocessing ===
        # Convert to spatial matrix format [B, W, 12, 12, 1]
        x = x.view(batch_size, 12, 12, window_size, 1)
        x = x.permute(0, 3, 4, 1, 2)  # [B, W, 1, 12, 12]

        batch_size, seq_len, _, height, width = x.size()

        # Initialize encoder states
        h_e = [torch.zeros(batch_size, self.hidden_dim, height, width).to(x.device)] * 2
        c_e = [torch.zeros(batch_size, self.hidden_dim, height, width).to(x.device)] * 2

        # Encoding process
        for t in range(seq_len):
            for layer_idx, layer in enumerate(self.encoder):
                h_e[layer_idx], c_e[layer_idx] = layer(
                    input_tensor=x[:, t, :, :, :] if layer_idx == 0 else h_e[layer_idx - 1],
                    cur_state=(h_e[layer_idx], c_e[layer_idx]))

        # Decoding process
        predictions = []
        decoder_input = torch.zeros_like(h_e[-1])  # (B, 64, H, W)
        for _ in range(self.horizon):
            h_d = [h.clone() for h in h_e]
            c_d = [c.clone() for c in c_e]

            for layer_idx in range(2):
                h_d[layer_idx], c_d[layer_idx] = self.decoder[layer_idx](
                    decoder_input if layer_idx == 0 else h_d[layer_idx - 1],
                    (h_d[layer_idx], c_d[layer_idx])
                )

            # Generate prediction for the current time step
            output = h_d[-1].unsqueeze(2)  # (B, 64, 1, H, W)
            # Use the prediction as input for the next step (auto-regressive)
            decoder_input = h_d[-1]  # (B, 64, H, W)

            output = self.conv3d(output)  # (B, 1, 1, H, W)
            output = output.squeeze(1).squeeze(1)  # (B, H, W)
            output = output.reshape(batch_size, -1)
            predictions.append(output)

        # Combine all predictions
        output = torch.stack(predictions, dim=-1)
        return output


class ConvLSTMCell(nn.Module):
    """ConvLSTM cell implementation"""

    def __init__(self, input_dim, hidden_dim, kernel_size, padding):
        super(ConvLSTMCell, self).__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = padding

        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,  # Corresponding to 4 gates
            kernel_size=kernel_size,
            padding=padding
        )

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state

        # Concatenate input and hidden state
        combined = torch.cat([input_tensor, h_cur], dim=1)

        # Convolution to obtain four gates
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)

        # Compute gate values
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        # Update cell state
        c_next = f * c_cur + i * g
        # Update hidden state
        h_next = o * torch.tanh(c_next)

        return h_next, c_next

