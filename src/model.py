"""
Module định nghĩa kiến trúc ĐẦY ĐỦ CẢ 4 MÔ HÌNH của dự án LAB04 (`src/model.py` — Cách 1):

1. Mô hình trọng tâm — Multilayer Perceptron (PyTorch `nn.Module`, bám sát Slide 6):
   - `BostonHousingDataset(Dataset)`: đóng gói dữ liệu `(X, y)` thành Tensor.
   - `BostonMLPNet(nn.Module)`: tách rõ `__init__` (khai báo từng tầng `nn.Linear`, `nn.ReLU`, `nn.Dropout`)
     và `forward(self, x)` (mô tả rõ luồng dữ liệu qua các tầng).
   - `PyTorchMLPRegressor`: wrapper gọn nhẹ phục vụ `predict`, `save`/`load` (`.pth`), `get_layer_stats()`
     và ủy quyền phần `Loss`, `Optimizer`, `Training Loop` sang `src/train.py`.
2. Ba mô hình hồi quy đối chiếu (Baseline Models):
   - `Linear Regression` (OLS), `Decision Tree` (CART), `Random Forest` (Ensemble 100 cây).
   - Kèm `NumPySequentialMLP` và các lớp `*Compat` phục vụ Unit Tests & fallback offline.
"""

import json
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.init as init
    from torch.utils.data import Dataset
    HAS_PYTORCH = True
except ImportError:
    HAS_PYTORCH = False

HAS_TENSORFLOW = False  # Dự án sử dụng hoàn toàn PyTorch

try:
    from sklearn.ensemble import RandomForestRegressor as SklearnRandomForestRegressor
    from sklearn.linear_model import LinearRegression as SklearnLinearRegression
    from sklearn.tree import DecisionTreeRegressor as SklearnDecisionTreeRegressor
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


def get_device() -> Any:
    """Tự động chọn GPU (CUDA) nếu khả dụng, ngược lại dùng CPU."""
    if HAS_PYTORCH:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return "cpu"


def get_backend_info() -> Dict[str, Any]:
    """Trả về thông tin backend đang sử dụng cho MLP (PyTorch) và Baselines (scikit-learn)."""
    device_str = str(get_device()) if HAS_PYTORCH else "cpu"
    return {
        "has_pytorch": HAS_PYTORCH,
        "has_tensorflow": False,
        "has_sklearn": HAS_SKLEARN,
        "device": device_str,
        "mlp_backend": f"PyTorch (torch.nn.Module | {device_str.upper()})" if HAS_PYTORCH else "NumPySequentialMLP (Exact Adam + Backprop)",
        "baseline_backend": "scikit-learn" if HAS_SKLEARN else "NumPy/SciPy Exact Regression Engine",
    }


class TrainingHistoryCompat:
    """Lưu lịch sử huấn luyện theo từng epoch (tương thích thuộc tính `.history` và `.epoch`)."""

    def __init__(self, history_dict: Dict[str, List[float]]) -> None:
        self.history = history_dict
        self.epoch = list(range(len(history_dict.get("loss", []))))


# =============================================================================
# PHẦN 1 (BÁM SÁT SLIDE 6): DEFINE MODEL — NEURAL NETWORK ARCHITECTURE (PYTORCH)
# =============================================================================
if HAS_PYTORCH:
    def _make_activation(act_name: str) -> nn.Module:
        key = str(act_name).lower().strip()
        if key == "relu":
            return nn.ReLU()
        if key == "leaky_relu":
            return nn.LeakyReLU(0.01)
        if key == "tanh":
            return nn.Tanh()
        if key == "sigmoid":
            return nn.Sigmoid()
        return nn.Identity()

    class BostonHousingDataset(Dataset):
        """Custom PyTorch Dataset lưu trữ ma trận đặc trưng X và nhãn giá nhà y (MEDV)."""

        def __init__(self, X: np.ndarray, y: np.ndarray) -> None:
            self.X = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32)
            self.y = torch.tensor(np.asarray(y, dtype=np.float32).reshape(-1, 1), dtype=torch.float32)

        def __len__(self) -> int:
            return len(self.X)

        def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
            return self.X[idx], self.y[idx]

    class BostonMLPNet(nn.Module):
        """
        Kiến trúc mạng nơ-ron đa tầng PyTorch (`nn.Module`) viết tường minh theo Slide 6:
        - `__init__(self, ...)`: định nghĩa các tầng `nn.Linear`, hàm kích hoạt `nn.ReLU`, `nn.Dropout`.
        - `forward(self, x)`: định nghĩa luồng lan truyền thuận (forward pass) của dữ liệu qua từng tầng.
        """

        def __init__(
            self,
            input_dim: int,
            hidden_units: List[int],
            hidden_activations: Optional[List[str]] = None,
            output_activation: str = "linear",
            dropout_rate: float = 0.0,
        ) -> None:
            super().__init__()
            self.input_dim = int(input_dim)
            self.hidden_units = [int(u) for u in hidden_units]
            self.hidden_activations = list(hidden_activations or ["relu"] * len(self.hidden_units))
            self.output_activation = str(output_activation).lower()
            self.dropout_rate = float(dropout_rate)

            self.hidden_layers = nn.ModuleList()
            self.activations = nn.ModuleList()
            self.dropouts = nn.ModuleList()
            self.layer_specs: List[Tuple[str, nn.Module, str]] = []

            prev_dim = self.input_dim
            for idx, (units, act_name) in enumerate(zip(self.hidden_units, self.hidden_activations), start=1):
                linear = nn.Linear(prev_dim, units)
                if act_name.lower() in ("relu", "leaky_relu"):
                    init.kaiming_normal_(linear.weight, nonlinearity="relu")
                else:
                    init.xavier_uniform_(linear.weight)
                init.zeros_(linear.bias)

                self.hidden_layers.append(linear)
                self.activations.append(_make_activation(act_name))
                self.layer_specs.append((f"hidden_layer_{idx}", linear, act_name.lower()))

                if self.dropout_rate > 0.0:
                    drop = nn.Dropout(p=self.dropout_rate)
                    self.dropouts.append(drop)
                    self.layer_specs.append((f"dropout_{idx}", drop, "none"))
                else:
                    self.dropouts.append(nn.Identity())

                prev_dim = units

            self.output_layer = nn.Linear(prev_dim, 1)
            init.xavier_uniform_(self.output_layer.weight)
            init.zeros_(self.output_layer.bias)
            self.layer_specs.append(("output_layer", self.output_layer, self.output_activation))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = x
            for linear, act, drop in zip(self.hidden_layers, self.activations, self.dropouts):
                out = linear(out)
                out = act(out)
                out = drop(out)
            out = self.output_layer(out)
            return out

    class PyTorchMLPRegressor:
        """
        Wrapper cho `BostonMLPNet`:
        - Quản lý cấu hình kiến trúc, thiết bị (`cuda`/`cpu`), suy luận (`predict`),
          thống kê trọng số từng tầng (`get_layer_stats`) và lưu/nạp checkpoint `.pth`.
        - Phần Loss, Optimizer và Training Loop được tách độc lập sang `src/train.py`.
        """

        def __init__(
            self,
            input_dim: int,
            hidden_units: List[int],
            hidden_activations: Optional[List[str]] = None,
            output_activation: str = "linear",
            learning_rate: float = 0.005,
            l2_lambda: float = 0.0,
            dropout_rate: float = 0.0,
            loss_name: str = "mean_squared_error",
            optimizer_name: str = "adam",
            random_state: int = 42,
            architecture_name: str = "PyTorch_MLP_Regressor",
        ) -> None:
            self.input_dim = int(input_dim)
            self.hidden_units = [int(u) for u in hidden_units]
            self.hidden_activations = list(hidden_activations or ["relu"] * len(self.hidden_units))
            self.output_activation = str(output_activation).lower()
            self.learning_rate = float(learning_rate)
            self.l2_lambda = float(l2_lambda)
            self.dropout_rate = float(dropout_rate)
            self.loss_name = str(loss_name)
            self.optimizer_name = str(optimizer_name)
            self.random_state = int(random_state)
            self.name = str(architecture_name)

            torch.manual_seed(self.random_state)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.random_state)

            self.device = get_device()
            self.model = BostonMLPNet(
                input_dim=self.input_dim,
                hidden_units=self.hidden_units,
                hidden_activations=self.hidden_activations,
                output_activation=self.output_activation,
                dropout_rate=self.dropout_rate,
            ).to(self.device)
            self.best_epoch_ = 0

        def fit(
            self,
            X: np.ndarray,
            y: np.ndarray,
            epochs: int = 100,
            batch_size: int = 32,
            validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
            early_stopping_cfg: Optional[Dict[str, Any]] = None,
            verbose: int = 0,
            **kwargs: Any,
        ) -> TrainingHistoryCompat:
            """Ủy quyền vòng lặp huấn luyện sang `src/train.py` (giữ tương thích cho CV/Tuning/Tests)."""
            from src.train import build_criterion, build_optimizer, fit_pytorch_mlp

            criterion = build_criterion(self.loss_name)
            optimizer = build_optimizer(
                self.model.parameters(),
                optimizer_name=self.optimizer_name,
                learning_rate=self.learning_rate,
                weight_decay=self.l2_lambda,
            )
            history, best_epoch = fit_pytorch_mlp(
                model=self.model,
                X_train=X,
                y_train=y,
                criterion=criterion,
                optimizer=optimizer,
                device=self.device,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=validation_data,
                early_stopping_cfg=early_stopping_cfg,
                random_state=self.random_state,
                verbose=verbose,
            )
            self.best_epoch_ = best_epoch
            return history

        def predict(self, X: np.ndarray, verbose: int = 0) -> np.ndarray:
            self.model.eval()
            with torch.no_grad():
                x_tensor = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32, device=self.device)
                preds = self.model(x_tensor).cpu().numpy()
            return preds.astype(np.float64)

        def count_params(self) -> int:
            return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

        def get_layer_stats(self) -> List[Dict[str, Any]]:
            """Trích xuất thống kê trọng số từng tầng phục vụ `src/model_summary.py`."""
            stats = []
            for name, module, act in self.model.layer_specs:
                if isinstance(module, nn.Linear):
                    w = module.weight.detach().cpu().numpy()
                    b = module.bias.detach().cpu().numpy()
                    stats.append({
                        "name": name,
                        "shape": f"({module.in_features} -> {module.out_features})",
                        "activation": act,
                        "params": int(w.size + b.size),
                        "w_mean": float(np.mean(w)),
                        "w_std": float(np.std(w)),
                        "w_l2_norm": float(np.linalg.norm(w)),
                    })
                elif isinstance(module, nn.Dropout):
                    stats.append({
                        "name": name,
                        "shape": "(dropout)",
                        "activation": "none",
                        "params": 0,
                        "w_mean": 0.0,
                        "w_std": 0.0,
                        "w_l2_norm": 0.0,
                    })
            return stats

        def save(self, filepath: Union[str, Path]) -> Path:
            target_path = Path(filepath)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "format": "LAB04_PYTORCH_MLP_PTH",
                "state_dict": self.model.state_dict(),
                "config": {
                    "input_dim": self.input_dim,
                    "hidden_units": self.hidden_units,
                    "hidden_activations": self.hidden_activations,
                    "output_activation": self.output_activation,
                    "learning_rate": self.learning_rate,
                    "l2_lambda": self.l2_lambda,
                    "dropout_rate": self.dropout_rate,
                    "loss_name": self.loss_name,
                    "optimizer_name": self.optimizer_name,
                    "random_state": self.random_state,
                    "architecture_name": self.name,
                    "total_params": self.count_params(),
                },
            }
            torch.save(checkpoint, target_path)
            return target_path


# =============================================================================
# PHẦN 2: FACTORY KHỞI TẠO & NẠP MÔ HÌNH MLP + 3 MÔ HÌNH BASELINE
# =============================================================================
def build_mlp_model(
    input_dim: int,
    config: Optional[Dict[str, Any]] = None,
) -> Any:
    """Khởi tạo mô hình MLP Regression bằng PyTorch (ưu tiên) hoặc NumPySequentialMLP fallback."""
    mlp_cfg = (config or {}).get("mlp_model", {})
    hidden_layers_cfg = mlp_cfg.get(
        "hidden_layers",
        [
            {"units": 32, "activation": "relu", "name": "hidden_layer_1"},
            {"units": 16, "activation": "relu", "name": "hidden_layer_2"},
        ],
    )
    output_cfg = mlp_cfg.get("output_layer", {"units": 1, "activation": "linear", "name": "output_layer"})

    learning_rate = float(mlp_cfg.get("learning_rate", 0.005))
    l2_lambda = float(mlp_cfg.get("l2_lambda", 0.0))
    dropout_rate = float(mlp_cfg.get("dropout_rate", 0.0))
    loss_fn = str(mlp_cfg.get("loss", "mean_squared_error"))
    optimizer_name = str(mlp_cfg.get("optimizer", "adam"))
    metrics_list = list(mlp_cfg.get("metrics", ["mae", "mape"]))
    random_state = int((config or {}).get("data", {}).get("random_state", 42))
    arch_name = str(mlp_cfg.get("architecture_name", "PyTorch_MLP_Regressor"))

    hidden_units = [int(item.get("units", 32)) for item in hidden_layers_cfg]
    hidden_acts = [str(item.get("activation", "relu")) for item in hidden_layers_cfg]
    out_act = str(output_cfg.get("activation", "linear"))

    if HAS_PYTORCH:
        return PyTorchMLPRegressor(
            input_dim=int(input_dim),
            hidden_units=hidden_units,
            hidden_activations=hidden_acts,
            output_activation=out_act,
            learning_rate=learning_rate,
            l2_lambda=l2_lambda,
            dropout_rate=dropout_rate,
            loss_name=loss_fn,
            optimizer_name=optimizer_name,
            random_state=random_state,
            architecture_name=arch_name,
        )

    model = NumPySequentialMLP(
        input_dim=int(input_dim),
        hidden_units=hidden_units,
        hidden_activations=hidden_acts,
        output_activation=out_act,
        learning_rate=learning_rate,
        l2_lambda=l2_lambda,
        dropout_rate=dropout_rate,
        random_state=random_state,
    )
    model.compile(optimizer=optimizer_name, loss=loss_fn, metrics=metrics_list, learning_rate=learning_rate)
    return model


def load_mlp_model(filepath: Union[str, Path], config: Optional[Dict[str, Any]] = None) -> Any:
    """Nạp mô hình MLP PyTorch đã lưu từ tệp `.pth` (có fallback đọc `.npz`/zip nếu cần)."""
    target_path = Path(filepath)
    if not target_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp mô hình MLP tại: {target_path}")

    if HAS_PYTORCH and target_path.suffix.lower() in (".pth", ".pt"):
        device = get_device()
        checkpoint = torch.load(target_path, map_location=device, weights_only=False)
        cfg = checkpoint.get("config", {})
        regressor = PyTorchMLPRegressor(
            input_dim=int(cfg.get("input_dim", 13)),
            hidden_units=list(cfg.get("hidden_units", [32, 16])),
            hidden_activations=list(cfg.get("hidden_activations", ["relu", "relu"])),
            output_activation=str(cfg.get("output_activation", "linear")),
            learning_rate=float(cfg.get("learning_rate", 0.005)),
            l2_lambda=float(cfg.get("l2_lambda", 0.0)),
            dropout_rate=float(cfg.get("dropout_rate", 0.0)),
            loss_name=str(cfg.get("loss_name", "mean_squared_error")),
            optimizer_name=str(cfg.get("optimizer_name", "adam")),
            random_state=int(cfg.get("random_state", 42)),
            architecture_name=str(cfg.get("architecture_name", "PyTorch_MLP_Regressor")),
        )
        regressor.model.load_state_dict(checkpoint["state_dict"])
        regressor.model.eval()
        return regressor

    if zipfile.is_zipfile(target_path):
        with zipfile.ZipFile(target_path, "r") as zf:
            names = zf.namelist()
            if "weights.npz" in names and "config.json" in names:
                meta = json.loads(zf.read("config.json").decode("utf-8"))
                npz_path = target_path.with_name(target_path.stem + "_weights.npz")
                if not npz_path.exists():
                    zf.extract("weights.npz", path=target_path.parent)
                    (target_path.parent / "weights.npz").rename(npz_path)
                npz_data = np.load(npz_path)
                model = NumPySequentialMLP(
                    input_dim=int(meta.get("input_dim", 13)),
                    hidden_units=list(meta.get("hidden_units", [32, 16])),
                    hidden_activations=list(meta.get("hidden_activations", ["relu", "relu"])),
                    output_activation=str(meta.get("output_activation", "linear")),
                    learning_rate=float(meta.get("learning_rate", 0.005)),
                    l2_lambda=float(meta.get("l2_lambda", 0.0)),
                    dropout_rate=float(meta.get("dropout_rate", 0.0)),
                )
                n_layers = len([k for k in npz_data.files if k.startswith("W_")])
                model.weights = [npz_data[f"W_{i}"].copy() for i in range(n_layers)]
                model.biases = [npz_data[f"b_{i}"].copy() for i in range(n_layers)]
                return model

    raise RuntimeError(f"Không thể nạp tệp mô hình '{target_path}'. Hãy đảm bảo đã cài PyTorch và huấn luyện lại.")


def build_baseline_models(config: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Khởi tạo 3 mô hình hồi quy đối chiếu: Linear Regression, Decision Tree, Random Forest."""
    base_cfg = (config or {}).get("baseline_models", {})
    lr_cfg = base_cfg.get("linear_regression", {})
    dt_cfg = base_cfg.get("decision_tree", {})
    rf_cfg = base_cfg.get("random_forest", {})

    if HAS_SKLEARN:
        return {
            "Linear Regression": SklearnLinearRegression(
                fit_intercept=bool(lr_cfg.get("fit_intercept", True))
            ),
            "Decision Tree": SklearnDecisionTreeRegressor(
                max_depth=dt_cfg.get("max_depth", 6),
                min_samples_split=int(dt_cfg.get("min_samples_split", 5)),
                min_samples_leaf=int(dt_cfg.get("min_samples_leaf", 2)),
                random_state=int(dt_cfg.get("random_state", 42)),
            ),
            "Random Forest": SklearnRandomForestRegressor(
                n_estimators=int(rf_cfg.get("n_estimators", 100)),
                max_depth=rf_cfg.get("max_depth", 10),
                min_samples_split=int(rf_cfg.get("min_samples_split", 4)),
                min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
                max_features=rf_cfg.get("max_features", "sqrt"),
                random_state=int(rf_cfg.get("random_state", 42)),
            ),
        }

    return {
        "Linear Regression": LinearRegressionCompat(
            fit_intercept=bool(lr_cfg.get("fit_intercept", True))
        ),
        "Decision Tree": DecisionTreeRegressorCompat(
            max_depth=dt_cfg.get("max_depth", 6),
            min_samples_split=int(dt_cfg.get("min_samples_split", 5)),
            min_samples_leaf=int(dt_cfg.get("min_samples_leaf", 2)),
            random_state=int(dt_cfg.get("random_state", 42)),
        ),
        "Random Forest": RandomForestRegressorCompat(
            n_estimators=int(rf_cfg.get("n_estimators", 100)),
            max_depth=rf_cfg.get("max_depth", 10),
            min_samples_split=int(rf_cfg.get("min_samples_split", 4)),
            min_samples_leaf=int(rf_cfg.get("min_samples_leaf", 2)),
            max_features=rf_cfg.get("max_features", "sqrt"),
            random_state=int(rf_cfg.get("random_state", 42)),
        ),
    }


# =============================================================================
# PHẦN 3: CÁC LỚP TƯƠNG THÍCH NUMPY (PHỤC VỤ UNIT TESTS & FALLBACK OFFLINE)
# =============================================================================
class NumPySequentialMLP:
    """Cài đặt toán học tường minh của MLP (Forward + Backprop + Adam) bằng NumPy thuần."""

    def __init__(
        self,
        input_dim: int,
        hidden_units: Optional[List[int]] = None,
        hidden_activations: Optional[List[str]] = None,
        output_activation: str = "linear",
        learning_rate: float = 0.005,
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        beta_1: float = 0.9,
        beta_2: float = 0.999,
        epsilon: float = 1e-7,
        random_state: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_units = hidden_units or [32, 16]
        self.hidden_activations = hidden_activations or ["relu"] * len(self.hidden_units)
        self.output_activation = output_activation
        self.learning_rate = float(learning_rate)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(dropout_rate)
        self.beta_1 = float(beta_1)
        self.beta_2 = float(beta_2)
        self.epsilon = float(epsilon)
        self.random_state = int(random_state)
        self.loss_name = "mean_squared_error"
        self.metric_names = ["mae", "mape"]
        self.best_epoch_ = 0

        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        self._init_parameters()

    def _init_parameters(self) -> None:
        rng = np.random.RandomState(self.random_state)
        layer_dims = [self.input_dim] + list(self.hidden_units) + [1]
        self.weights, self.biases = [], []
        for idx in range(len(layer_dims) - 1):
            fan_in, fan_out = layer_dims[idx], layer_dims[idx + 1]
            std = np.sqrt(2.0 / fan_in) if idx < len(layer_dims) - 2 else np.sqrt(1.0 / fan_in)
            self.weights.append(rng.normal(0.0, std, size=(fan_in, fan_out)).astype(np.float64))
            self.biases.append(np.zeros((1, fan_out), dtype=np.float64))

    @staticmethod
    def _activate(z: np.ndarray, activation: str) -> np.ndarray:
        act = activation.lower()
        if act == "relu":
            return np.maximum(0.0, z)
        if act == "sigmoid":
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))
        if act == "tanh":
            return np.tanh(z)
        return z

    @staticmethod
    def _activate_derivative(z: np.ndarray, activation: str) -> np.ndarray:
        act = activation.lower()
        if act == "relu":
            return (z > 0.0).astype(np.float64)
        if act == "sigmoid":
            s = NumPySequentialMLP._activate(z, "sigmoid")
            return s * (1.0 - s)
        if act == "tanh":
            return 1.0 - np.tanh(z) ** 2
        return np.ones_like(z, dtype=np.float64)

    def compile(
        self,
        optimizer: str = "adam",
        loss: str = "mean_squared_error",
        metrics: Optional[List[str]] = None,
        learning_rate: Optional[float] = None,
    ) -> None:
        self.loss_name = loss
        self.metric_names = metrics or ["mae", "mape"]
        if learning_rate is not None:
            self.learning_rate = float(learning_rate)

    def _forward_pass(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        activations = [np.asarray(X, dtype=np.float64)]
        z_values = []
        for W, b, act_name in zip(self.weights, self.biases, list(self.hidden_activations) + [self.output_activation]):
            z = activations[-1] @ W + b
            z_values.append(z)
            activations.append(self._activate(z, act_name))
        return z_values, activations

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 100,
        batch_size: int = 32,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        validation_split: float = 0.0,
        early_stopping_cfg: Optional[Dict[str, Any]] = None,
        verbose: int = 0,
    ) -> TrainingHistoryCompat:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        if validation_data is not None:
            X_tr, y_tr = X_arr, y_arr
            X_val = np.asarray(validation_data[0], dtype=np.float64)
            y_val = np.asarray(validation_data[1], dtype=np.float64).reshape(-1, 1)
        elif validation_split > 0.0:
            n_tr = len(X_arr) - int(np.ceil(len(X_arr) * validation_split))
            X_tr, y_tr, X_val, y_val = X_arr[:n_tr], y_arr[:n_tr], X_arr[n_tr:], y_arr[n_tr:]
        else:
            X_tr, y_tr, X_val, y_val = X_arr, y_arr, None, None

        m_w = [np.zeros_like(W) for W in self.weights]
        v_w = [np.zeros_like(W) for W in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]

        history_dict: Dict[str, List[float]] = {"loss": [], "mae": [], "mape": []}
        if X_val is not None:
            history_dict.update({"val_loss": [], "val_mae": [], "val_mape": []})

        es_enabled = bool(early_stopping_cfg and early_stopping_cfg.get("enabled", False))
        patience = int(early_stopping_cfg.get("patience", 15)) if early_stopping_cfg else 15
        min_delta = float(early_stopping_cfg.get("min_delta", 0.001)) if early_stopping_cfg else 0.001
        restore_best = bool(early_stopping_cfg.get("restore_best_weights", True)) if early_stopping_cfg else True

        best_val_loss = float("inf")
        best_weights = [W.copy() for W in self.weights]
        best_biases = [b.copy() for b in self.biases]
        best_epoch, wait, t_step = 0, 0, 0
        rng = np.random.RandomState(self.random_state)
        all_acts = list(self.hidden_activations) + [self.output_activation]

        for epoch in range(int(epochs)):
            perm = rng.permutation(len(X_tr))
            X_shuf, y_shuf = X_tr[perm], y_tr[perm]
            for start_idx in range(0, len(X_tr), int(batch_size)):
                X_b = X_shuf[start_idx:start_idx + int(batch_size)]
                y_b = y_shuf[start_idx:start_idx + int(batch_size)]
                z_vals, acts = self._forward_pass(X_b)
                delta = (2.0 / len(X_b)) * (acts[-1] - y_b) * self._activate_derivative(z_vals[-1], all_acts[-1])

                grads_w, grads_b = [None] * len(self.weights), [None] * len(self.biases)
                for l_idx in range(len(self.weights) - 1, -1, -1):
                    grads_w[l_idx] = acts[l_idx].T @ delta + 2.0 * self.l2_lambda * self.weights[l_idx]
                    grads_b[l_idx] = np.sum(delta, axis=0, keepdims=True)
                    if l_idx > 0:
                        delta = (delta @ self.weights[l_idx].T) * self._activate_derivative(
                            z_vals[l_idx - 1], all_acts[l_idx - 1]
                        )

                t_step += 1
                for l_idx in range(len(self.weights)):
                    m_w[l_idx] = self.beta_1 * m_w[l_idx] + (1.0 - self.beta_1) * grads_w[l_idx]
                    v_w[l_idx] = self.beta_2 * v_w[l_idx] + (1.0 - self.beta_2) * (grads_w[l_idx] ** 2)
                    self.weights[l_idx] -= self.learning_rate * (m_w[l_idx] / (1.0 - self.beta_1 ** t_step)) / (
                        np.sqrt(v_w[l_idx] / (1.0 - self.beta_2 ** t_step)) + self.epsilon
                    )
                    m_b[l_idx] = self.beta_1 * m_b[l_idx] + (1.0 - self.beta_1) * grads_b[l_idx]
                    v_b[l_idx] = self.beta_2 * v_b[l_idx] + (1.0 - self.beta_2) * (grads_b[l_idx] ** 2)
                    self.biases[l_idx] -= self.learning_rate * (m_b[l_idx] / (1.0 - self.beta_1 ** t_step)) / (
                        np.sqrt(v_b[l_idx] / (1.0 - self.beta_2 ** t_step)) + self.epsilon
                    )

            tr_l, tr_mae, tr_mape = self.evaluate(X_tr, y_tr, verbose=0)
            history_dict["loss"].append(tr_l)
            history_dict["mae"].append(tr_mae)
            history_dict["mape"].append(tr_mape)

            if X_val is not None:
                va_l, va_mae, va_mape = self.evaluate(X_val, y_val, verbose=0)
                history_dict["val_loss"].append(va_l)
                history_dict["val_mae"].append(va_mae)
                history_dict["val_mape"].append(va_mape)
                if va_l < best_val_loss - min_delta:
                    best_val_loss, best_epoch, wait = va_l, epoch + 1, 0
                    best_weights = [W.copy() for W in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                else:
                    wait += 1
                    if es_enabled and wait >= patience:
                        break

        if X_val is not None and restore_best and best_val_loss < float("inf"):
            self.weights = [W.copy() for W in best_weights]
            self.biases = [b.copy() for b in best_biases]
        self.best_epoch_ = best_epoch if best_epoch > 0 else len(history_dict["loss"])
        return TrainingHistoryCompat(history_dict)

    def predict(self, X: np.ndarray, verbose: int = 0) -> np.ndarray:
        _, acts = self._forward_pass(np.asarray(X, dtype=np.float64))
        return acts[-1]

    def evaluate(self, X: np.ndarray, y: np.ndarray, verbose: int = 0) -> Tuple[float, float, float]:
        yt = np.asarray(y, dtype=np.float64).ravel()
        yp = self.predict(X, verbose=0).ravel()
        abs_err = np.abs(yt - yp)
        return float(np.mean((yt - yp) ** 2)), float(np.mean(abs_err)), float(np.mean(abs_err / np.maximum(np.abs(yt), 1e-8)) * 100.0)

    def get_weights(self) -> List[np.ndarray]:
        out = []
        for W, b in zip(self.weights, self.biases):
            out.extend([W.copy(), b.ravel().copy()])
        return out

    def set_weights(self, weight_list: List[np.ndarray]) -> None:
        self.weights = [np.asarray(weight_list[i], dtype=np.float64) for i in range(0, len(weight_list), 2)]
        self.biases = [np.asarray(weight_list[i + 1], dtype=np.float64).reshape(1, -1) for i in range(0, len(weight_list), 2)]

    def count_params(self) -> int:
        return int(sum(W.size + b.size for W, b in zip(self.weights, self.biases)))

    def save(self, filepath: Union[str, Path]) -> Path:
        target_path = Path(filepath)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        npz_path = target_path.with_name(target_path.stem + "_weights.npz")
        arrays = {}
        for idx, (W, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W_{idx}"], arrays[f"b_{idx}"] = W, b
        np.savez(npz_path, **arrays)
        meta = {
            "format": "LAB04_MLP_NUMPY_ARCHIVE",
            "input_dim": self.input_dim,
            "hidden_units": self.hidden_units,
            "hidden_activations": self.hidden_activations,
            "output_activation": self.output_activation,
            "learning_rate": self.learning_rate,
            "l2_lambda": self.l2_lambda,
            "dropout_rate": self.dropout_rate,
            "loss": self.loss_name,
            "metrics": self.metric_names,
            "total_params": self.count_params(),
        }
        with zipfile.ZipFile(target_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("config.json", json.dumps(meta, indent=2))
            zf.write(npz_path, arcname="weights.npz")
        return target_path


class LinearRegressionCompat:
    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept = bool(fit_intercept)
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionCompat":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        if self.fit_intercept:
            X_design = np.hstack([X_arr, np.ones((X_arr.shape[0], 1), dtype=np.float64)])
            theta, _, _, _ = np.linalg.lstsq(X_design, y_arr, rcond=None)
            self.coef_, self.intercept_ = theta[:-1], float(theta[-1])
        else:
            theta, _, _, _ = np.linalg.lstsq(X_arr, y_arr, rcond=None)
            self.coef_, self.intercept_ = theta, 0.0
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("LinearRegression chưa được fit!")
        return np.asarray(X, dtype=np.float64) @ self.coef_ + self.intercept_


class DecisionTreeRegressorCompat:
    def __init__(
        self,
        max_depth: Optional[int] = 6,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        max_features: Optional[Union[str, int]] = None,
        random_state: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = int(random_state)
        self.tree_: Optional[Dict[str, Any]] = None
        self.feature_importances_: Optional[np.ndarray] = None

    def _select_features(self, n_features: int, rng: np.random.RandomState) -> np.ndarray:
        if self.max_features is None:
            return np.arange(n_features)
        if self.max_features == "sqrt":
            k = max(1, int(np.sqrt(n_features)))
        elif self.max_features == "log2":
            k = max(1, int(np.log2(n_features)))
        elif isinstance(self.max_features, int):
            k = min(n_features, max(1, self.max_features))
        else:
            k = n_features
        return rng.choice(n_features, size=k, replace=False)

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int, rng: np.random.RandomState, importances: np.ndarray) -> Dict[str, Any]:
        n_samples, n_features = X.shape
        node_value = float(np.mean(y))
        current_sse = float(np.sum((y - node_value) ** 2))
        if (self.max_depth is not None and depth >= self.max_depth) or n_samples < self.min_samples_split or current_sse < 1e-12:
            return {"is_leaf": True, "value": node_value}

        best_feat, best_thresh, best_sse = None, None, current_sse
        for f_idx in self._select_features(n_features, rng):
            order = np.argsort(X[:, f_idx])
            col_s, y_s = X[order, f_idx], y[order]
            lhs_cnt = np.arange(1, n_samples)
            rhs_cnt = n_samples - lhs_cnt
            valid = (lhs_cnt >= self.min_samples_leaf) & (rhs_cnt >= self.min_samples_leaf) & (col_s[:-1] < col_s[1:])
            if not np.any(valid):
                continue
            cs_y, cs_y2 = np.cumsum(y_s)[:-1], np.cumsum(y_s ** 2)[:-1]
            tot_y, tot_y2 = float(cs_y[-1] + y_s[-1]), float(cs_y2[-1] + y_s[-1] ** 2)
            split_sse = (cs_y2 - (cs_y ** 2) / lhs_cnt) + ((tot_y2 - cs_y2) - ((tot_y - cs_y) ** 2) / rhs_cnt)
            split_sse[~valid] = np.inf
            pos = int(np.argmin(split_sse))
            if split_sse[pos] < best_sse:
                best_sse, best_feat = float(split_sse[pos]), int(f_idx)
                best_thresh = 0.5 * float(col_s[pos] + col_s[pos + 1])

        if best_feat is None or best_thresh is None:
            return {"is_leaf": True, "value": node_value}

        importances[best_feat] += max(0.0, current_sse - best_sse)
        mask = X[:, best_feat] <= best_thresh
        return {
            "is_leaf": False, "feature": best_feat, "threshold": best_thresh, "value": node_value,
            "left": self._build_tree(X[mask], y[mask], depth + 1, rng, importances),
            "right": self._build_tree(X[~mask], y[~mask], depth + 1, rng, importances),
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressorCompat":
        X_arr, y_arr = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64).ravel()
        imps = np.zeros(X_arr.shape[1], dtype=np.float64)
        self.tree_ = self._build_tree(X_arr, y_arr, 0, np.random.RandomState(self.random_state), imps)
        total = float(np.sum(imps))
        self.feature_importances_ = imps / total if total > 0 else imps
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.tree_ is None:
            raise RuntimeError("DecisionTreeRegressor chưa được fit!")
        preds = []
        for row in np.asarray(X, dtype=np.float64):
            node = self.tree_
            while not node["is_leaf"]:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            preds.append(float(node["value"]))
        return np.array(preds, dtype=np.float64)


class RandomForestRegressorCompat:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = 10,
        min_samples_split: int = 4,
        min_samples_leaf: int = 2,
        max_features: Optional[Union[str, int]] = None,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_split = int(min_samples_split)
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.random_state = int(random_state)
        self.estimators_: List[DecisionTreeRegressorCompat] = []
        self.feature_importances_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressorCompat":
        X_arr, y_arr = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64).ravel()
        n_samples, n_features = X_arr.shape
        rng = np.random.RandomState(self.random_state)
        self.estimators_ = []
        imp_sum = np.zeros(n_features, dtype=np.float64)
        eff_max_f = max(1, int(np.sqrt(n_features))) if self.max_features == "sqrt" else self.max_features

        for _ in range(self.n_estimators):
            idx = rng.choice(n_samples, size=n_samples, replace=True)
            tree = DecisionTreeRegressorCompat(
                max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf, max_features=eff_max_f,
                random_state=int(rng.randint(0, 10_000_000)),
            )
            tree.fit(X_arr[idx], y_arr[idx])
            self.estimators_.append(tree)
            if tree.feature_importances_ is not None:
                imp_sum += tree.feature_importances_
        total = float(np.sum(imp_sum))
        self.feature_importances_ = imp_sum / total if total > 0 else imp_sum
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.estimators_:
            raise RuntimeError("RandomForestRegressor chưa được fit!")
        return np.mean(np.column_stack([t.predict(X) for t in self.estimators_]), axis=1)