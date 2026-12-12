import copy
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def calculate_pehe(cate_true: np.ndarray, cate_pred: np.ndarray) -> float:
    """
    Calculate the PEHE (Precision in Estimation of Heterogeneous Effect) metric.
    """

    return np.sqrt(np.mean((cate_true - cate_pred) ** 2))

# ============================================================
# Reproducibility
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# Model
# ============================================================

class MLPRegressor(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dims,
        output_dim=1,
        activation="relu",
        dropout=0.0,
    ):
        super().__init__()

        activations = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "tanh": nn.Tanh,
        }

        if activation not in activations:
            raise ValueError(f"Unknown activation: {activation}")

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(activations[activation]())

            if dropout > 0:
                layers.append(nn.Dropout(dropout))

            prev_dim = hidden_dim

        # Linear output for regression
        layers.append(nn.Linear(prev_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


# ============================================================
# Standardization
# ============================================================

class StandardScaler:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x):
        self.mean = x.mean(dim=0, keepdim=True)
        self.std = x.std(dim=0, keepdim=True).clamp_min(1e-8)
        return self

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse_transform(self, x):
        return x * self.std + self.mean


def make_loss(config):
    if config["loss"] == "mse":
        return nn.MSELoss()

    if config["loss"] == "smooth_l1":
        return nn.SmoothL1Loss()

    raise ValueError(f"Unknown loss: {config['loss']}")

def make_optimizer2(model, config, lr):
    name = config["optimizer"].lower()

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=config["weight_decay"],
        )

    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=config["weight_decay"],
        )

    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=config["momentum"],
            weight_decay=config["weight_decay"],
        )

    raise ValueError(f"Unknown optimizer: {name}")

def train_model_continual(
    train_0,
    label_0,
    train_1,
    label_1,
    test1,
    test0,
    config,
    true_cate,
    device
):
    set_seed(config["seed"])

    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ========================================================
    # Convert to tensors
    # ========================================================

    train_0 = torch.as_tensor(train_0, dtype=torch.float32)
    label_0 = torch.as_tensor(
        label_0, dtype=torch.float32
    ).reshape(-1)

    train_1 = torch.as_tensor(train_1, dtype=torch.float32)
    label_1 = torch.as_tensor(
        label_1, dtype=torch.float32
    ).reshape(-1)

    test0 = torch.as_tensor(test0, dtype=torch.float32)
    test1 = torch.as_tensor(test1, dtype=torch.float32)

    # ========================================================
    # Normalize X
    #
    # Use the same feature scaler for both models.
    # Fit it using all training features.
    # ========================================================

    x_scaler = None

    if config["normalize_X"]:
        x_scaler = StandardScaler().fit(
            torch.cat([train_0, train_1], dim=0)
        )

        train_0 = x_scaler.transform(train_0)
        train_1 = x_scaler.transform(train_1)
        test0 = x_scaler.transform(test0)
        test1 = x_scaler.transform(test1)

    # ========================================================
    # Normalize Y separately for the two outcome models
    # ========================================================

    y_scaler_0 = None
    y_scaler_1 = None

    if config["normalize_y"]:
        y_scaler_0 = StandardScaler().fit(
            label_0.unsqueeze(1)
        )

        y_scaler_1 = StandardScaler().fit(
            label_1.unsqueeze(1)
        )

        label_0 = y_scaler_0.transform(
            label_0.unsqueeze(1)
        ).squeeze(1)

        label_1 = y_scaler_1.transform(
            label_1.unsqueeze(1)
        ).squeeze(1)

    # ========================================================
    # Model 0
    #
    # Train exclusively on treatment/control group 0.
    # ========================================================

    model_0 = MLPRegressor(
        input_dim=config["input_dim"],
        hidden_dims=config["hidden_dims"],
        output_dim=config["output_dim"],
        activation=config["activation"],
        dropout=config["dropout"],
    ).to(device)

    optimizer_0 = make_optimizer2(model_0, config, config["lr1"])
    criterion_0 = make_loss(config)

    loader_0 = DataLoader(
        TensorDataset(train_0, label_0),
        batch_size=config["batch_size"],
        shuffle=True,
    )

    history_0 = []

    for epoch in range(config["epochs1"]):
        model_0.train()

        epoch_loss = 0.0
        n_samples = 0

        for xb, yb in loader_0:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer_0.zero_grad()

            pred = model_0(xb)
            loss = criterion_0(pred, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model_0.parameters(),
                max_norm=1.0,
            )

            optimizer_0.step()

            epoch_loss += loss.item() * len(xb)
            n_samples += len(xb)

        epoch_loss /= n_samples
        history_0.append(epoch_loss)

        if (epoch + 1) % 10 == 0:
            lr = optimizer_0.param_groups[0]["lr"]

            print(
                f"[Model 0] Epoch {epoch + 1:4d} | "
                f"loss={epoch_loss:.6f} | "
                f"lr={lr:.2e}"
            )

    # ========================================================
    # Save model 0
    #
    # This is an in-memory copy of the trained parameters.
    # ========================================================

    model_0_state = copy.deepcopy(model_0.state_dict())

    # ========================================================
    # Model 1
    #
    # Initialize model 1 from the trained model 0.
    # ========================================================

    model_1 = MLPRegressor(
        input_dim=config["input_dim"],
        hidden_dims=config["hidden_dims"],
        output_dim=config["output_dim"],
        activation=config["activation"],
        dropout=config["dropout"],
    ).to(device)

    model_1.load_state_dict(model_0_state)

    optimizer_1 = make_optimizer2(model_1, config, config["lr2"])
    criterion_1 = make_loss(config)

    loader_1 = DataLoader(
        TensorDataset(train_1, label_1),
        batch_size=config["batch_size"],
        shuffle=True,
    )

    history_1 = []

    # ========================================================
    # Fine-tune model 1 on treatment group 1
    # ========================================================

    for epoch in range(config["epochs2"]):
        model_1.train()

        epoch_loss = 0.0
        n_samples = 0

        for xb, yb in loader_1:
            xb = xb.to(device)
            yb = yb.to(device)

            optimizer_1.zero_grad()

            pred = model_1(xb)
            loss = criterion_1(pred, yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model_1.parameters(),
                max_norm=1.0,
            )

            optimizer_1.step()

            epoch_loss += loss.item() * len(xb)
            n_samples += len(xb)

        epoch_loss /= n_samples
        # history_1.append(epoch_loss)

        if (epoch + 1) % 2 == 0:
            lr = optimizer_1.param_groups[0]["lr"]

            print(
                f"[Model 1] Epoch {epoch + 1:4d} | "
                f"loss={epoch_loss:.6f} | "
                f"lr={lr:.2e}"
            )

    # ========================================================
    # Prediction
    # ========================================================

        model_0.eval()
        model_1.eval()

        with torch.no_grad():
            # Control potential outcome
            pred0 = model_0(test0.to(device))

            # Treatment potential outcome
            pred1 = model_1(test1.to(device))

        pred0 = pred0.cpu()
        pred1 = pred1.cpu()

        # ========================================================
        # Inverse transform predictions
        # ========================================================

        if y_scaler_0 is not None:
            pred0 = y_scaler_0.inverse_transform(
                pred0.unsqueeze(1)
            ).squeeze(1)

        if y_scaler_1 is not None:
            pred1 = y_scaler_1.inverse_transform(
                pred1.unsqueeze(1)
            ).squeeze(1)

        # ========================================================
        # CATE
        # ========================================================

        cate_hat = pred1 - pred0

        # ========================================================
        # PEHE
        # ========================================================

        pehe = calculate_pehe(
            true_cate,
            cate_hat.numpy(),
        )
        history_1.append(pehe)
    return (
        model_0,
        model_1,
        (pred1.numpy(), pred0.numpy()), # cate_hat.numpy(),
        pehe,
        {
            "model_0": history_0,
            "model_1": history_1,
        },
    )

