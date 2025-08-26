import torch
import torch.nn as nn


class ConvLSTMGeantModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, kernel_size=(3, 1), num_layers=2, horizon=12):
        """ConvLSTM-TM model (Scheme 2: supports arbitrary number of nodes, unfolded as 1D)

        Args:
            input_dim: Number of input channels
            hidden_dim: ConvLSTM hidden layer dimension
            kernel_size: Convolution kernel size (recommended (3,1), convolution only along node dimension)
            num_layers: Number of ConvLSTM layers
            horizon: Prediction horizon
        """
        super(ConvLSTMGeantModel, self).__init__()
        self.hidden_dim = hidden_dim
        self.horizon = horizon
        self.num_layers = num_layers

        # Encoder
        self.encoder = nn.ModuleList([
            ConvLSTMGeantCell(input_dim if i == 0 else hidden_dism,
                         hidden_dim,
                         kernel_size,
                         padding=(kernel_size[0] // 2, kernel_size[1] // 2))
            for i in range(num_layers)
        ])

        # Decoder
        self.decoder = nn.ModuleList([
            ConvLSTMGeantCell(hidden_dim,
                         hidden_dim,
                         kernel_size,
                         padding=(kernel_size[0] // 2, kernel_size[1] // 2))
            for _ in range(num_layers)
        ])

        # Output layer (3D convolution → node prediction)
        self.conv3d = nn.Sequential(
            nn.Conv3d(in_channels=hidden_dim,
                      out_channels=1,
                      kernel_size=(1, 3, 1),   # Temporal dim=1, node dim=3, width=1
                      padding=(0, 1, 0)),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Input: (B, N, W, 1)
        Output: (B, N, horizon)
        """
        batch_size, num_nodes, window_size, _ = x.shape

        # Convert into 1D "image": H=num_nodes, W=1
        x = x.view(batch_size, num_nodes, window_size, 1, 1)   # [B, N, W, 1, 1]
        x = x.permute(0, 2, 4, 1, 3)  # [B, W, 1, N, 1]

        batch_size, seq_len, _, height, width = x.size()

        # Initialize encoder hidden states
        h_e = [torch.zeros(batch_size, self.hidden_dim, height, width).to(x.device) for _ in range(self.num_layers)]
        c_e = [torch.zeros(batch_size, self.hidden_dim, height, width).to(x.device) for _ in range(self.num_layers)]

        # Encoding
        for t in range(seq_len):
            for layer_idx, layer in enumerate(self.encoder):
                h_e[layer_idx], c_e[layer_idx] = layer(
                    input_tensor=x[:, t, :, :, :] if layer_idx == 0 else h_e[layer_idx - 1],
                    cur_state=(h_e[layer_idx], c_e[layer_idx]))

        # Decoding
        predictions = []
        decoder_input = torch.zeros_like(h_e[-1])  # (B, C, H, W)
        h_d, c_d = h_e.copy(), c_e.copy()

        for _ in range(self.horizon):
            for layer_idx, layer in enumerate(self.decoder):
                h_d[layer_idx], c_d[layer_idx] = layer(
                    decoder_input if layer_idx == 0 else h_d[layer_idx - 1],
                    (h_d[layer_idx], c_d[layer_idx])
                )

            # Current prediction
            output = h_d[-1].unsqueeze(2)  # (B, C, 1, H, W)
            decoder_input = h_d[-1]

            output = self.conv3d(output)  # (B, 1, 1, H, W)
            output = output.squeeze(1).squeeze(1).squeeze(-1)  # (B, H)
            predictions.append(output)

        # Stack horizon steps
        output = torch.stack(predictions, dim=-1)  # (B, N, horizon)
        return output


class ConvLSTMGeantCell(nn.Module):
    """ConvLSTM cell"""

    def __init__(self, input_dim, hidden_dim, kernel_size, padding):
        super(ConvLSTMGeantCell, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=padding
        )

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state

        combined = torch.cat([input_tensor, h_cur], dim=1)  # (B, C_in+C_hid, H, W)
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)

        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)

        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

