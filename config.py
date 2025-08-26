import argparse


class Config:
    def __init__(self):
        self.parser = argparse.ArgumentParser()

    def parse(self):
        self.parser.add_argument('--lr', type=float, default=0.0001)
        self.parser.add_argument('--batch_size', type=int, default=32)
        self.parser.add_argument('--epochs', type=int, default=500)
        self.parser.add_argument('--patience', type=int, default=10)

        self.parser.add_argument('--device', type=str, default='gpu:0')
        self.parser.add_argument('--dataset', type=str, default='abilene')

        self.parser.add_argument('--model', type=str, default='lstm')
        self.parser.add_argument('--input_dim', type=int, default=1)
        self.parser.add_argument('--hidden_dim', type=int, default=64)
        self.parser.add_argument('--window_size', type=int, default=24)
        self.parser.add_argument('--horizon', type=int, default=12)

        # LSTM/GRU model config
        self.parser.add_argument('--num_layers', type=int, default=2)

        # DynaFlow model config
        self.parser.add_argument('--num_blocks', type=int, default=3)
        self.parser.add_argument('--num_heads', type=int, default=4)
        self.parser.add_argument('--k_neighbors', type=int, default=5)
        self.parser.add_argument('--allow_self_loops', action='store_true', default=False)

        args = self.parser.parse_args()
        return args
