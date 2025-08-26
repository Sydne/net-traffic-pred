import torch
import logging
import os
import datetime
import time
import re
import random
import numpy as np
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.cnn_lstm import CNNLSTMModel
from models.cnn_lstm_geant import CNNLSTMGeantModel
from models.convlstm import ConvLSTMModel
from models.convlstm_geant import ConvLSTMGeantModel
from models.dynaflow import DynaFlowModel
from models.lstm import LSTMModel
from models.gru import GRUModel
from data import prepare_data
from utils import calc_scaled_metrics, calc_scaled_metrics_per_step
from config import Config


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(device_str: str) -> torch.device:
    """Determine and configure the appropriate PyTorch device.

    Args:
        device_str: Device specification string (e.g., 'gpu:0', 'cpu')

    Returns:
        Configured torch.device instance
    """
    cuda_match = re.match(r'gpu:(\d+)', device_str.lower())

    if cuda_match:  # GPU specification
        gpu_id = int(cuda_match.group(1))

        if not torch.cuda.is_available():
            logger.warning('CUDA not available. Falling back to CPU.')
            return torch.device('cpu')

        if gpu_id >= torch.cuda.device_count():
            logger.warning(f'GPU {gpu_id} not available. Falling back to CPU.')
            return torch.device('cpu')

        device = torch.device(f'cuda:{gpu_id}')
        logger.info(
            f"Using GPU {gpu_id}: {torch.cuda.get_device_name(gpu_id)}"
        )
        return device

    if device_str.lower() == 'cpu':  # CPU specification
        return torch.device('cpu')

    # Invalid input fallback
    logger.warning(f'Invalid device specifier "{device_str}". Using CPU instead.')
    return torch.device('cpu')


if __name__ == "__main__":
    setup_seed(42)
    # ==================== Training Configuration ====================
    config = Config()
    args = config.parse()

    output_dir = "results/{}_ws_{}_hz_{}".format(args.model, args.window_size, args.horizon)
    os.makedirs(output_dir, exist_ok=True)

    current_time = datetime.datetime.now()
    cur_time = current_time.strftime('%Y-%m-%d_%H-%M-%S')

    if args.model in ['dynaflow']:
        suffix = 'k' + str(args.k_neighbors) + '_' + cur_time
    else:
        suffix = cur_time

    loss_file = "loss_" + suffix + ".txt"
    loss_file_path = os.path.join(output_dir, loss_file)

    model_file = "model_" + suffix + ".pt"
    model_file_path = os.path.join(output_dir, model_file)

    log_file = "log_" + suffix + ".txt"
    log_file_path = os.path.join(output_dir, log_file)

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.DEBUG,
        handlers=[
            logging.FileHandler(log_file_path, mode="w"),  # Output to file
            logging.StreamHandler(),  # Output to console
        ],
    )
    logger = logging.getLogger(__name__)
    logger.info("Config info: {}".format(args))

    device = get_device(args.device)

    # ==================== Initialization ====================
    train_set, val_set, test_set, scaler, cols = prepare_data(
            "data/" + args.dataset + "/data.csv",
            window_size=args.window_size,
            horizon=args.horizon
        )
    logger.info(f"Dataset ({args.dataset}) sizes: Train - {len(train_set)}, Val - {len(val_set)}, Test - {len(test_set)}")

    # Create DataLoaders
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    train_size = len(train_loader.dataset)
    val_size = len(val_loader.dataset)
    test_size = len(test_loader.dataset)

    # Initialize model
    model_name = args.model
    if model_name == "dynaflow":
        model = DynaFlowModel(
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            window_size=args.window_size,
            horizon=args.horizon,
            num_blocks=args.num_blocks,
            num_heads=args.num_heads,
            k_neighbors=args.k_neighbors,
            allow_self_loops=args.allow_self_loops
        )
    elif model_name == "lstm":
        model = LSTMModel(
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            horizon=args.horizon,
            num_layers=args.num_layers
        )
    elif model_name == "gru":
        model = GRUModel(
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            horizon=args.horizon,
            num_layers=args.num_layers
        )
    elif model_name == "cnn-lstm":
        if args.dataset == "abilene":
            model = CNNLSTMModel(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                horizon=args.horizon,
                num_layers=args.num_layers
            )
        elif args.dataset == "geant":
            model = CNNLSTMGeantModel(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                horizon=args.horizon,
                num_layers=args.num_layers
            )
    elif model_name == "convlstm":
        if args.dataset == "abilene":
            model = ConvLSTMModel(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                horizon=args.horizon,
                num_layers=args.num_layers
            )
        elif args.dataset == "geant":
            model = ConvLSTMGeantModel(
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                horizon=args.horizon,
                num_layers=args.num_layers
            )
    else:
        error_msg = f"Model '{model_name}' is not supported under dataset {args.dataset}"
        logger.error(error_msg)
        raise ValueError(error_msg)
    model.to(device)

    # Loss function & optimizer
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5, threshold=1e-4,
                                                           cooldown=1)

    # ==================== Training Loop ====================
    best_val_loss = float('inf')
    early_stop_counter = 0
    with open(loss_file_path, "w") as f:
        f.write("epoch\ttrain_loss\tval_loss\t|\ttrain_rse\tval_rse\t|\ttrain_mae\tval_mae\t|\ttrain_mse\tval_mse\t|\ttrain_rmse\tval_rmse\n")

    train_begin = time.time()
    # Training
    for epoch in range(args.epochs):
        train_loss, train_rse, train_mae, train_mse, train_rmse = 0, 0, 0, 0, 0
        model.train()

        for x, y in tqdm(train_loader, desc=f"Epoch {epoch + 1} [Train]"):
            x, y = x.to(device), y.to(device)  # x: (batch, nodes, seq_len, 1)

            optimizer.zero_grad()
            pred = model(x)  # pred: (batch, nodes, output_dim)
            y = y.squeeze(-1)  # y: (batch, nodes, pred_len, 1) → (batch, nodes, pred_len)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # Gradient clipping
            optimizer.step()

            rse, mae, mse, rmse = calc_scaled_metrics(pred, y)
            train_loss += loss.item() * x.size(0)
            train_rse += rse * x.size(0)
            train_mae += mae * x.size(0)
            train_mse += mse * x.size(0)
            train_rmse += rmse * x.size(0)

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss, val_rse, val_mae, val_mse, val_rmse = 0, 0, 0, 0, 0
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                pred = model(x)
                y = y.squeeze(-1)
                loss = criterion(pred, y)

                rse, mae, mse, rmse = calc_scaled_metrics(pred, y)
                val_loss += loss.item() * x.size(0)
                val_rse += rse * x.size(0)
                val_mae += mae * x.size(0)
                val_mse += mse * x.size(0)
                val_rmse += rmse * x.size(0)

        # Compute mean loss
        train_loss /= train_size
        train_rse /= train_size
        train_mae /= train_size
        train_mse /= train_size
        train_rmse /= train_size
        val_loss /= val_size
        val_rse /= val_size
        val_mae /= val_size
        val_mse /= val_size
        val_rmse /= val_size

        with open(loss_file_path, "a") as f:  # Open a file in append mode
            f.write(
                f"{epoch + 1}\t{train_loss:.8f}\t{val_loss:.8f}\t|\t{train_rse:.8f}\t{val_rse:.8f}\t|\t{train_mae:.8f}\t{val_mae:.8f}\t|\t{train_mse:.8f}\t{val_mse:.8f}\t|\t{train_rmse:.8f}\t{val_rmse:.8f}\n")

        # Learning rate scheduling & Early stopping
        scheduler.step(val_loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_file_path)
            early_stop_counter = 0
            logger.info(
                f"Epoch {epoch + 1} | Train Loss: {train_loss:.8f} | Val Loss: {val_loss:.8f} | Best Loss: {best_val_loss:.8f} | Patience: {early_stop_counter}")
        else:
            early_stop_counter += 1
            logger.info(
                f"Epoch {epoch + 1} | Train Loss: {train_loss:.8f} | Val Loss: {val_loss:.8f} | Best Loss: {best_val_loss:.8f} | Patience: {early_stop_counter}")
            if early_stop_counter >= args.patience:
                logger.info("Early stopping triggered!")
                break

    train_dur = time.time() - train_begin
    logger.info(f"Training duration: {train_dur:.2f}")

    # ==================== Testing Stage ====================
    model.load_state_dict(torch.load(model_file_path))
    model.eval()
    test_loss, test_rse, test_mae, test_mse, test_rmse = 0, 0, 0, 0, 0

    test_mse_per_step_total = None
    test_mae_per_step_total = None
    test_rmse_per_step_total = None
    test_rse_per_step_total = None

    test_begin = time.time()
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            y = y.squeeze(-1)
            loss = criterion(pred, y)
            rse, mae, mse, rmse = calc_scaled_metrics(pred, y)
            rse_per_step, mae_per_step, mse_per_step, rmse_per_step = calc_scaled_metrics_per_step(pred,
                                                                                                                  y)
            test_loss += loss.item() * x.size(0)
            test_rse += rse * x.size(0)
            test_mae += mae * x.size(0)
            test_mse += mse * x.size(0)
            test_rmse += rmse * x.size(0)

            if test_mse_per_step_total is None:
                test_mse_per_step_total = mse_per_step * x.size(0)
                test_mae_per_step_total = mae_per_step * x.size(0)
                test_rmse_per_step_total = rmse_per_step * x.size(0)
                test_rse_per_step_total = rse_per_step * x.size(0)
            else:
                test_mse_per_step_total += mse_per_step * x.size(0)
                test_mae_per_step_total += mae_per_step * x.size(0)
                test_rmse_per_step_total += rmse_per_step * x.size(0)
                test_rse_per_step_total += rse_per_step * x.size(0)

    test_dur = time.time() - test_begin
    logger.info(f"Inference time: {test_dur:.2f}")

    test_loss /= test_size
    test_rse /= test_size
    test_mae /= test_size
    test_mse /= test_size
    test_rmse /= test_size

    test_mse_per_step_avg = test_mse_per_step_total / test_size
    test_mae_per_step_avg = test_mae_per_step_total / test_size
    test_rmse_per_step_avg = test_rmse_per_step_total / test_size
    test_rse_per_step_avg = test_rse_per_step_total / test_size

    logger.info(f"Test Loss: {test_loss:.8f} | RSE: {test_rse:.8f} | MAE: {test_mae:.8f} | MSE: {test_mse:.8f} | RMSE: {test_rmse:.8f}")

    for i, (rse_i, mse_i, rmse_i, mae_i) in enumerate(
            zip(test_rse_per_step_avg, test_mse_per_step_avg, test_rmse_per_step_avg, test_mae_per_step_avg)):
        logger.info(f"Step {i + 1}: RSE: {rse_i.item():.8f} | MSE: {mse_i.item():.8f} | RMSE: {rmse_i.item():.8f} | MAE: {mae_i.item():.8f}")
