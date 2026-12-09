import os
import mlflow
import pandas as pd
import numpy as np

from pathlib import Path

ART = Path("artifacts/retrained")

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5009"
)


def main():

    # Configuration MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    mlflow.set_experiment("California Housing MLP")

    # Vérification des artefacts
    artifacts = {
        "preprocessor": str(ART / "preprocessor.joblib"),
        "architecture": str(ART / "architecture.json"),
        "weights": str(ART / "weights.npz"),
        "config": str(ART / "config.json")
    }

    for name, path in artifacts.items():

        if not Path(path).is_file():
            raise FileNotFoundError(
                f"Missing artifact: {name} -> {path}"
            )

    # Exemple de données d'entrée
    example = pd.DataFrame({
        "MedInc": [5.0],
        "HouseAge": [25.0],
        "AveRooms": [6.0],
        "AveBedrms": [1.1],
        "Population": [1200.0],
        "AveOccup": [3.0],
        "Latitude": [34.05],
        "Longitude": [-118.25]
    })

    with mlflow.start_run(
        run_name="Portable_Model_Packaging"
    ):

        # Packaging MLflow
        model_info = mlflow.pyfunc.log_model(

            name="housing_model",

            python_model="src/mlflow_model.py",

            artifacts=artifacts,

            code_paths=[
                "src",
                "housing_features.py"
            ],

            input_example=example,

            pip_requirements="requirements.txt"
        )

        print("Model URI:", model_info.model_uri)

        # Rechargement du modèle
        loaded_model = mlflow.pyfunc.load_model(
            model_info.model_uri
        )

        # Test de prédiction
        predictions = loaded_model.predict(example)

        predictions = np.asarray(predictions)

        assert predictions.size == 1
        assert np.isfinite(predictions).all()
        assert (predictions >= 0).all()

        print("Prediction USD:", predictions)
        print("Model loading and prediction: OK")

        # Enregistrement uniquement après
        # la réussite du test
        registered_model = mlflow.register_model(
            model_uri=model_info.model_uri,
            name="CaliforniaHousingMLP"
        )

        print(
            "Registered model version:",
            registered_model.version
        )


if __name__ == "__main__":
    main()