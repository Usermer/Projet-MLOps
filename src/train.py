
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
import mlflow
from src.data_validation import validate_data
from src.model_validation import validate_model
from pathlib import Path

from src.preprocessing import (
    load_dataset,
    split_data,
    make_preprocessor
)

from src.model import build_mlp
from src.evaluate import metrics


CONFIG_PATH = Path("artifacts/config.json")
ART = Path("artifacts/retrained")


def main():

    # ==========================================
    # 1. Load configuration
    # ==========================================

    config = json.loads(CONFIG_PATH.read_text())

    cfg = config["model"]
    seed = config["seed"]
    epochs = config["epochs"]
    alpha = config["alpha"]

    tf.keras.utils.set_random_seed(seed)

    # MLflow: Log parameters
    mlflow.log_params(cfg)

    mlflow.log_params({
        "epochs": epochs,
        "alpha": alpha,
        "seed": seed
    })

    # ==========================================
    # 2. Load and split data
    # ==========================================

    X, y = load_dataset()

    X_train, X_val, X_test, y_train, y_val, y_test = (
        split_data(X, y, seed=seed)
    )

    # ==========================================
    # 3. Combine training and validation sets
    # ==========================================

    X_dev = pd.concat([X_train, X_val])
    y_dev = pd.concat([y_train, y_val])

    # ==========================================
    # 4. Fit preprocessing pipeline
    # ==========================================

    pp = make_preprocessor()

    D = pp.fit_transform(X_dev, y_dev)
    T = pp.transform(X_test)

    # ==========================================
    # 5. Build model
    # ==========================================

    model = build_mlp(D.shape[1], cfg)

    # ==========================================
    # 6. Sample weights
    # ==========================================

    threshold = y_dev.quantile(0.8)

    weights = np.where(
        y_dev >= threshold, alpha, 1.0
    )

    # ==========================================
    # 7. Train model
    # ==========================================

    model.fit(
        D,
        np.log1p(y_dev),
        sample_weight=weights,
        epochs=epochs,
        batch_size=cfg["batch_size"],
        verbose=1
    )

    # ==========================================
    # 8. Evaluate model
    # ==========================================

    log_predictions = model.predict(T, verbose=0)

    predictions = np.expm1(
        log_predictions.ravel()
    )

    predictions = np.maximum(predictions, 0)

    results = metrics(y_test, predictions)

    
    print("Test metrics:", results)

    # MLflow: Log metrics
    mlflow.log_metrics(results)
    accepted = validate_model(results)

    mlflow.set_tag(
        "model_validation",
        "accepted" if accepted else "rejected"
    )

    if not accepted:

        raise ValueError(
            "Model does not meet quality requirements"
        )

    # ==========================================
    # 9. Save artifacts
    # ==========================================

    ART.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        pp, ART / "preprocessor.joblib"
    )

    model.save(ART / "model.keras")

    (ART / "metrics.json").write_text(
        json.dumps(results, indent=2)
    )

    (ART / "config.json").write_text(
        json.dumps(config, indent=2)
    )

    # ==========================================
    # 10. MLflow: Log artifacts
    # ==========================================

    mlflow.log_artifacts(
        str(ART),
        artifact_path="model_artifacts"
    )

    print("Training completed successfully")


# ==========================================
# 11. MLflow experiment and run
# ==========================================

if __name__ == "__main__":

    mlflow.set_tracking_uri(
        "http://127.0.0.1:5009"
    )

    mlflow.set_experiment(
        "California Housing MLP"
    )

    with mlflow.start_run(
        run_name="MLP_Final_Training"
    ) as run:

        print("MLflow Run ID:", run.info.run_id)

        main()
