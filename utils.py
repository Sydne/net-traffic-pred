import torch


EPS = 1e-8


def rse(preds, labels):
    return torch.sum((preds - labels) ** 2) / torch.sum((labels - labels.mean()) ** 2)


def mae(preds, labels):
    return torch.mean(torch.abs(preds - labels))


def mse(preds, labels):
    return torch.mean((preds - labels) ** 2)


def rmse(preds, labels):
    return torch.sqrt(torch.mean((preds - labels) ** 2))


def rse_per_step(preds, labels):
    # preds, labels: (batch, nodes, pred_len)
    numerator = torch.sum((preds - labels) ** 2, dim=(0, 1))  # sum over B and N → shape (T,)
    denominator = torch.sum((labels - labels.mean()) ** 2, dim=(0, 1))  # sum over B and N → shape (T,)
    return numerator / denominator  # shape: (T,)


def mae_per_step(preds, labels):
    return torch.mean(torch.abs(preds - labels), dim=(0, 1))  # shape: (T,)


def mse_per_step(preds, labels):
    return torch.mean((preds - labels) ** 2, dim=(0, 1))  # shape: (T,)


def rmse_per_step(preds, labels):
    return torch.sqrt(torch.mean((preds - labels) ** 2, dim=(0, 1)))  # shape: (T,)


def calc_scaled_metrics(preds, labels):
    return rse(preds, labels), mae(preds, labels), mse(preds, labels), rmse(preds, labels)


def calc_scaled_metrics_per_step(preds, labels):
    return (rse_per_step(preds, labels), mae_per_step(preds, labels), mse_per_step(preds, labels),
            rmse_per_step(preds, labels))
