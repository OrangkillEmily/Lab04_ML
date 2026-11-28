"""
Module huấn luyện mô hình (`src/train.py`) cho dự án LAB04: MLP Regression (PyTorch Edition).

Trách nhiệm của module:
1. Choose a Loss Function & Optimizer :
   - `build_criterion(loss_name)`: chọn độc lập `nn.MSELoss()`, `nn.L1Loss()`, `nn.SmoothL1Loss()`.
   - `build_optimizer(model.parameters(), ...)`: chọn độc lập `optim.Adam`, `optim.SGD`, `optim.RMSprop`.
2. Write the Training Loop (6 bước chuẩn PyTorch):
   - `train_one_epoch(...)`: thực thi tường minh đúng 6 bước chuẩn PyTorch:
     (1) Move Data to Device -> (2) Zero Gradients -> (3) Forward Pass ->
     (4) Calculate Loss -> (5) Backward Pass -> (6) Optimization Step.
   - `fit_pytorch_mlp(...)`: điều phối vòng lặp qua các epochs, theo dõi `MSE/MAE/MAPE`
     trên `Train_sub` (`323` mẫu) và `Validation` (`81` mẫu) kèm `EarlyStopping`.
3. Huấn luyện 3 mô hình học máy đối chiếu (`Linear Regression`, `Decision Tree`, `Random Forest`)
   trên `X_train_scaled` (`404` mẫu), lưu toàn bộ artifacts (`.pth`, `.pkl`, `.csv`, `.json`) và vẽ biểu đồ.
"""

import copy
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.model import (
    HAS_PYTORCH,
    TrainingHistoryCompat,
    build_baseline_models,
    build_mlp_model,
    get_backend_info,
)
from src.tracking import create_run, finish_run, update_progress, write_log
from src.utils import (
    ensure_dir,
    get_current_timestamp,
    get_project_root,
    load_config,
    load_object,
    save_json,
    save_object,
    set_global_seeds,
)
from src.visualize import (
    create_stage_figure_dir,
    plot_mlp_training_loss_curve,
    plot_train_val_test_split,
    plot_training_time_comparison,
    plot_training_vs_validation_loss,
)

if HAS_PYTORCH:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader
    from src.model import BostonHousingDataset

ROOT_DIR = get_project_root()
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODEL_DIR = ROOT_DIR / "models"


# =============================================================================
# BƯỚC 2 (SLIDE 7): CHOOSE A LOSS FUNCTION AND OPTIMIZER
# =============================================================================
if HAS_PYTORCH:
    def build_criterion(loss_name: str = "mean_squared_error") -> nn.Module:
        """Khởi tạo hàm mất mát (Criterion) độc lập — dễ đổi giữa MSELoss, L1Loss, SmoothL1Loss."""
        key = str(loss_name).lower().strip()
        if key in ("mse", "mean_squared_error"):
            return nn.MSELoss()
        if key in ("mae", "l1", "mean_absolute_error"):
            return nn.L1Loss()
        if key in ("huber", "smooth_l1"):
            return nn.SmoothL1Loss()
        raise ValueError(f"Hàm mất mát '{loss_name}' chưa được hỗ trợ. Chọn: mse, mae, huber.")

    def build_optimizer(
        model_parameters: Any,
        optimizer_name: str = "adam",
        learning_rate: float = 0.005,
        weight_decay: float = 0.0,
        momentum: float = 0.9,
    ) -> optim.Optimizer:
        """Khởi tạo bộ tối ưu (Optimizer) độc lập — dễ đổi giữa Adam, SGD, RMSprop."""
        key = str(optimizer_name).lower().strip()
        if key == "adam":
            return optim.Adam(model_parameters, lr=float(learning_rate), weight_decay=float(weight_decay))
        if key == "sgd":
            return optim.SGD(
                model_parameters,
                lr=float(learning_rate),
                momentum=float(momentum),
                weight_decay=float(weight_decay),
            )
        if key == "rmsprop":
            return optim.RMSprop(model_parameters, lr=float(learning_rate), weight_decay=float(weight_decay))
        raise ValueError(f"Optimizer '{optimizer_name}' chưa được hỗ trợ. Chọn: adam, sgd, rmsprop.")

    # =========================================================================
    # BƯỚC 3 (SLIDE 8–9): WRITE THE TRAINING LOOP (6 BƯỚC CHUẨN PYTORCH)
    # =========================================================================
    def train_one_epoch(
        model: nn.Module,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
    ) -> float:
        """
        Thực thi 1 epoch huấn luyện đúng 6 bước chuẩn PyTorch (Slide 8–9):
          1. Move Data to Device (.to(device))
          2. Zero Gradients (optimizer.zero_grad())
          3. Forward Pass (outputs = model(data))
          4. Calculate Loss (loss = criterion(outputs, labels))
          5. Backward Pass (loss.backward())
          6. Optimization Step (optimizer.step())
        """
        model.train()
        running_loss = 0.0
        n_batches = 0

        for data, labels in train_loader:
            # 1. Move data to device (GPU if available, otherwise CPU)
            data = data.to(device)
            labels = labels.to(device)

            # 2. Zero gradients (important before each batch)
            optimizer.zero_grad()

            # 3. Forward pass: compute model outputs
            outputs = model(data)

            # 4. Calculate loss
            loss = criterion(outputs, labels)

            # 5. Backward pass: compute gradients
            loss.backward()

            # 6. Optimization step: update weights
            optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        return running_loss / max(n_batches, 1)

    def evaluate_pytorch_metrics(
        model: nn.Module,
        X: np.ndarray,
        y: np.ndarray,
        device: torch.device,
    ) -> Tuple[float, float, float]:
        """Đánh giá MSE, MAE, MAPE (%) ở chế độ suy luận (`model.eval()` + `torch.no_grad()`)."""
        model.eval()
        with torch.no_grad():
            x_tensor = torch.tensor(np.asarray(X, dtype=np.float32), dtype=torch.float32, device=device)
            y_pred = model(x_tensor).cpu().numpy().ravel()
        y_true = np.asarray(y, dtype=np.float64).ravel()
        err = y_true - y_pred
        mse = float(np.mean(err ** 2))
        mae = float(np.mean(np.abs(err)))
        mape = float(np.mean(np.abs(err) / np.maximum(np.abs(y_true), 1e-8)) * 100.0)
        return mse, mae, mape

    def fit_pytorch_mlp(
        model: nn.Module,
        X_train: np.ndarray,
        y_train: np.ndarray,
        criterion: nn.Module,
        optimizer: optim.Optimizer,
        device: torch.device,
        epochs: int = 100,
        batch_size: int = 32,
        validation_data: Optional[Tuple[np.ndarray, np.ndarray]] = None,
        early_stopping_cfg: Optional[Dict[str, Any]] = None,
        random_state: int = 42,
        verbose: int = 0,
    ) -> Tuple[TrainingHistoryCompat, int]:
        """Điều phối vòng lặp huấn luyện qua các epochs kèm DataLoader và EarlyStopping."""
        torch.manual_seed(int(random_state))
        dataset = BostonHousingDataset(X_train, y_train)
        generator = torch.Generator()
        generator.manual_seed(int(random_state))
        train_loader = DataLoader(dataset, batch_size=int(batch_size), shuffle=True, generator=generator)

        es_cfg = early_stopping_cfg or {}
        es_enabled = bool(es_cfg.get("enabled", True)) and (validation_data is not None)
        patience = int(es_cfg.get("patience", 15))
        min_delta = float(es_cfg.get("min_delta", 0.001))
        restore_best = bool(es_cfg.get("restore_best_weights", True))

        history: Dict[str, List[float]] = {
            "loss": [], "mae": [], "mape": [],
            "val_loss": [], "val_mae": [], "val_mape": [],
        }

        best_val_loss = float("inf")
        best_state = copy.deepcopy(model.state_dict())
        best_epoch = 1
        no_improve = 0

        X_val = validation_data[0] if validation_data is not None else None
        y_val = validation_data[1] if validation_data is not None else None

        for epoch in range(1, int(epochs) + 1):
            train_one_epoch(model, train_loader, criterion, optimizer, device)

            tr_mse, tr_mae, tr_mape = evaluate_pytorch_metrics(model, X_train, y_train, device)
            history["loss"].append(tr_mse)
            history["mae"].append(tr_mae)
            history["mape"].append(tr_mape)

            if X_val is not None and y_val is not None:
                val_mse, val_mae, val_mape = evaluate_pytorch_metrics(model, X_val, y_val, device)
                history["val_loss"].append(val_mse)
                history["val_mae"].append(val_mae)
                history["val_mape"].append(val_mape)

                if val_mse < best_val_loss - min_delta:
                    best_val_loss = val_mse
                    best_epoch = epoch
                    best_state = copy.deepcopy(model.state_dict())
                    no_improve = 0
                else:
                    no_improve += 1
                    if es_enabled and no_improve >= patience:
                        break

            if verbose and (epoch == 1 or epoch % 10 == 0):
                msg = f"Epoch [{epoch}/{epochs}] - Train MSE: {tr_mse:.4f}"
                if X_val is not None:
                    msg += f" | Val MSE: {history['val_loss'][-1]:.4f}"
                print(msg)

        if es_enabled and restore_best:
            model.load_state_dict(best_state)

        final_best_epoch = best_epoch if validation_data is not None else len(history["loss"])

        if validation_data is None:
            history.pop("val_loss")
            history.pop("val_mae")
            history.pop("val_mape")

        return TrainingHistoryCompat(history), final_best_epoch


def load_training_splits() -> Dict[str, Any]:
    """Đọc các tập dữ liệu huấn luyện và kiểm định từ `data/processed/`."""
    required_files = [
        "X_train_scaled.pkl",
        "y_train.pkl",
        "X_train_sub.pkl",
        "y_train_sub.pkl",
        "X_val_scaled.pkl",
        "y_val.pkl",
        "y_test.pkl",
    ]
    for fname in required_files:
        fpath = PROCESSED_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(
                f"Không tìm thấy tệp dữ liệu '{fname}' tại {PROCESSED_DIR}. "
                "Vui lòng chạy src/preprocess.py trước."
            )

    return {
        "X_train_scaled": np.asarray(load_object(PROCESSED_DIR / "X_train_scaled.pkl"), dtype=np.float64),
        "y_train": np.asarray(load_object(PROCESSED_DIR / "y_train.pkl"), dtype=np.float64).ravel(),
        "X_train_sub": np.asarray(load_object(PROCESSED_DIR / "X_train_sub.pkl"), dtype=np.float64),
        "y_train_sub": np.asarray(load_object(PROCESSED_DIR / "y_train_sub.pkl"), dtype=np.float64).ravel(),
        "X_val_scaled": np.asarray(load_object(PROCESSED_DIR / "X_val_scaled.pkl"), dtype=np.float64),
        "y_val": np.asarray(load_object(PROCESSED_DIR / "y_val.pkl"), dtype=np.float64).ravel(),
        "y_test": np.asarray(load_object(PROCESSED_DIR / "y_test.pkl"), dtype=np.float64).ravel(),
    }


def main(run_id: Optional[str] = None) -> Dict[str, Any]:
    """Thực thi toàn bộ giai đoạn huấn luyện cho PyTorch MLP Regression và 3 mô hình Baseline."""
    own_run = run_id is None
    if own_run:
        run_id = create_run()

    start_time = time.perf_counter()
    write_log(run_id, "TRAINING", "START", "Bắt đầu huấn luyện mô hình MLP Regression và 3 mô hình Baseline.")

    try:
        config = load_config()
        random_state = int(config.get("data", {}).get("random_state", 42))
        set_global_seeds(random_state)

        splits = load_training_splits()
        X_train_scaled = splits["X_train_scaled"]
        y_train = splits["y_train"]
        X_train_sub = splits["X_train_sub"]
        y_train_sub = splits["y_train_sub"]
        X_val_scaled = splits["X_val_scaled"]
        y_val = splits["y_val"]
        y_test = splits["y_test"]

        ensure_dir(MODEL_DIR)
        stage_fig_dir = create_stage_figure_dir(run_id, "training")

        mlp_cfg = config.get("mlp_model", {})
        epochs = int(mlp_cfg.get("epochs", 100))
        batch_size = int(mlp_cfg.get("batch_size", 32))
        es_cfg = mlp_cfg.get("early_stopping", {"enabled": True, "patience": 15, "restore_best_weights": True})

        backend_info = get_backend_info()
        training_times: Dict[str, float] = {}

        print("\n" + "=" * 65)
        print("BƯỚC 4: HUẤN LUYỆN MÔ HÌNH MLP & BASELINE MODELS (MODEL TRAINING)")
        print("=" * 65)
        print(f"[INFO] Backend MLP      : {backend_info['mlp_backend']}")
        print(f"[INFO] Backend Baselines: {backend_info['baseline_backend']}")

        # ------------------------------------------------------------------
        # 1. HUẤN LUYỆN MULTILAYER PERCEPTRON (MLP) REGRESSION (SLIDE 6–9)
        # ------------------------------------------------------------------
        input_dim = int(X_train_scaled.shape[1])
        mlp_model = build_mlp_model(input_dim=input_dim, config=config)

        mlp_start = time.perf_counter()
        if HAS_PYTORCH and hasattr(mlp_model, "model"):
            # Slide 7: Chọn hàm mất mát (Criterion) & bộ tối ưu (Optimizer)
            criterion = build_criterion(mlp_cfg.get("loss", "mean_squared_error"))
            optimizer = build_optimizer(
                mlp_model.model.parameters(),
                optimizer_name=mlp_cfg.get("optimizer", "adam"),
                learning_rate=float(mlp_cfg.get("learning_rate", 0.005)),
                weight_decay=float(mlp_cfg.get("l2_lambda", 0.0)),
            )
            # Slide 8–9: Chạy vòng lặp huấn luyện 6 bước chuẩn PyTorch
            history_obj, best_epoch = fit_pytorch_mlp(
                model=mlp_model.model,
                X_train=X_train_sub,
                y_train=y_train_sub,
                criterion=criterion,
                optimizer=optimizer,
                device=mlp_model.device,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val_scaled, y_val),
                early_stopping_cfg=es_cfg,
                random_state=random_state,
                verbose=0,
            )
            mlp_model.best_epoch_ = best_epoch
        else:
            history_obj = mlp_model.fit(
                X_train_sub,
                y_train_sub,
                epochs=epochs,
                batch_size=batch_size,
                validation_data=(X_val_scaled, y_val),
                early_stopping_cfg=es_cfg,
                verbose=0,
            )
            best_epoch = int(getattr(mlp_model, "best_epoch_", int(np.argmin(history_obj.history["val_loss"]) + 1)))

        mlp_elapsed = round(time.perf_counter() - mlp_start, 4)
        training_times["MLP Regression"] = mlp_elapsed

        mlp_save_path = MODEL_DIR / "mlp_regression.pth"
        mlp_model.save(mlp_save_path)

        history_dict = {
            k: [round(float(v), 6) for v in vals]
            for k, vals in history_obj.history.items()
        }
        epochs_ran = len(history_dict.get("loss", []))

        history_df = pd.DataFrame(history_dict)
        history_df.insert(0, "epoch", np.arange(1, epochs_ran + 1))
        history_df.to_csv(MODEL_DIR / "mlp_training_history.csv", index=False)
        save_json(
            {
                "run_id": run_id,
                "epochs_configured": epochs,
                "epochs_executed": epochs_ran,
                "best_epoch": best_epoch,
                "batch_size": batch_size,
                "history": history_dict,
            },
            MODEL_DIR / "mlp_training_history.json",
        )

        print(
            f"[DONE] MLP Regression     : {mlp_elapsed:.4f}s | Epochs={epochs_ran}/{epochs} (Best Epoch={best_epoch}) "
            f"| Final Train MSE={history_dict['loss'][-1]:.4f}, Best Val MSE={min(history_dict['val_loss']):.4f}"
        )

        update_progress(
            run_id,
            "TRAINING - MLP Regression",
            "SUCCESS",
            input_data={
                "train_sub_shape": list(X_train_sub.shape),
                "val_shape": list(X_val_scaled.shape),
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": mlp_cfg.get("learning_rate", 0.005),
            },
            output_data={
                "epochs_executed": epochs_ran,
                "best_epoch": best_epoch,
                "initial_train_mse": history_dict["loss"][0],
                "final_train_mse": history_dict["loss"][-1],
                "best_val_mse": float(min(history_dict["val_loss"])),
                "best_val_mae": float(min(history_dict["val_mae"])),
                "training_time_seconds": mlp_elapsed,
                "saved_model": "models/mlp_regression.pth",
            },
        )
        write_log(
            run_id,
            "TRAINING - MLP Regression",
            "SUCCESS",
            f"Huấn luyện MLP hoàn tất sau {epochs_ran} epochs ({mlp_elapsed}s), Best Val MSE={min(history_dict['val_loss']):.4f}.",
        )

        # ------------------------------------------------------------------
        # 2. HUẤN LUYỆN 3 MÔ HÌNH ĐỐI CHIẾU (BASELINE MODELS)
        # ------------------------------------------------------------------
        baseline_models = build_baseline_models(config)
        baseline_filenames = {
            "Linear Regression": "linear_regression.pkl",
            "Decision Tree": "decision_tree.pkl",
            "Random Forest": "random_forest.pkl",
        }

        for model_name, model_inst in baseline_models.items():
            b_start = time.perf_counter()
            model_inst.fit(X_train_scaled, y_train)
            b_elapsed = round(time.perf_counter() - b_start, 4)
            training_times[model_name] = b_elapsed

            b_path = MODEL_DIR / baseline_filenames[model_name]
            save_object(model_inst, b_path)

            print(f"[DONE] {model_name:<18} : {b_elapsed:.4f}s | Đã lưu tại: {b_path.relative_to(ROOT_DIR)}")

            update_progress(
                run_id,
                f"TRAINING - {model_name}",
                "SUCCESS",
                input_data={
                    "train_shape": list(X_train_scaled.shape),
                    "parameters": config.get("baseline_models", {}).get(
                        model_name.lower().replace(" ", "_"), {}
                    ),
                },
                output_data={
                    "model_name": model_name,
                    "training_time_seconds": b_elapsed,
                    "saved_model": f"models/{baseline_filenames[model_name]}",
                },
            )
            write_log(
                run_id,
                f"TRAINING - {model_name}",
                "SUCCESS",
                f"Huấn luyện {model_name} hoàn tất trong {b_elapsed}s.",
            )

        # ------------------------------------------------------------------
        # 3. LƯU METADATA VÀ VẼ BIỂU ĐỒ QUÁ TRÌNH HUẤN LUYỆN
        # ------------------------------------------------------------------
        saved_figures = []
        saved_figures.extend(plot_train_val_test_split(y_train_sub, y_val, y_test, stage_dir=stage_fig_dir))
        saved_figures.extend(plot_mlp_training_loss_curve(history_dict, stage_dir=stage_fig_dir))
        saved_figures.extend(
            plot_training_vs_validation_loss(history_dict, best_epoch=best_epoch, stage_dir=stage_fig_dir)
        )
        saved_figures.extend(plot_training_time_comparison(training_times, stage_dir=stage_fig_dir))

        training_metadata = {
            "run_id": run_id,
            "timestamp": get_current_timestamp("iso"),
            "backend_info": backend_info,
            "data_shapes": {
                "X_train_scaled": list(X_train_scaled.shape),
                "X_train_sub": list(X_train_sub.shape),
                "X_val_scaled": list(X_val_scaled.shape),
            },
            "mlp_architecture": {
                "layers": [
                    {"name": "input_layer", "units": input_dim, "activation": "none"},
                    *mlp_cfg.get("hidden_layers", []),
                    mlp_cfg.get("output_layer", {"units": 1, "activation": "linear"}),
                ],
                "optimizer": mlp_cfg.get("optimizer", "adam"),
                "learning_rate": mlp_cfg.get("learning_rate", 0.005),
                "loss": mlp_cfg.get("loss", "mean_squared_error"),
                "epochs_configured": epochs,
                "epochs_executed": epochs_ran,
                "best_epoch": best_epoch,
                "batch_size": batch_size,
            },
            "training_times_seconds": training_times,
            "saved_models": [
                "models/mlp_regression.pth",
                "models/linear_regression.pkl",
                "models/decision_tree.pkl",
                "models/random_forest.pkl",
                "models/standard_scaler.pkl",
            ],
        }
        save_json(training_metadata, MODEL_DIR / "training_metadata.json")

        total_duration = round(time.perf_counter() - start_time, 4)

        update_progress(
            run_id,
            "TRAINING",
            "SUCCESS",
            input_data={"models": list(training_times.keys())},
            output_data={
                "training_metadata": training_metadata,
                "saved_figures": saved_figures,
                "duration_seconds": total_duration,
            },
        )
        write_log(run_id, "TRAINING", "SUCCESS", f"Hoàn tất toàn bộ giai đoạn Training trong {total_duration}s.")

        if own_run:
            finish_run(run_id, "SUCCESS")

        return training_metadata

    except Exception as exc:
        update_progress(run_id, "TRAINING", "FAILED", error=str(exc))
        write_log(run_id, "TRAINING", "FAILED", str(exc))
        if own_run:
            finish_run(run_id, "FAILED")
        raise


if __name__ == "__main__":
    main()