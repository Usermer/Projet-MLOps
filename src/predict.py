
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from tensorflow import keras


ART = Path("artifacts/retrained")


class HousingPredictor:

    def __init__(self, artifact_dir=ART):

        artifact_dir = Path(artifact_dir)

        self.preprocessor = joblib.load(
            artifact_dir / "preprocessor.joblib"
        )

        self.model = keras.models.load_model(
            artifact_dir / "model.keras",
            compile=False
        )

        self.config = json.loads(
            (artifact_dir / "config.json").read_text()
        )

    def predict(self, data):

        df = pd.DataFrame(data)

        df = df[self.config["features"]]

        X_processed = self.preprocessor.transform(df)

        log_predictions = self.model.predict(
            X_processed, verbose=0
        )

        predictions = np.expm1(
            log_predictions.ravel()
        )

        predictions = np.maximum(predictions, 0)

        return predictions * self.config["target_unit_usd"]

if __name__ == "__main__":

    predictor = HousingPredictor()

    new_data = [{
        "MedInc": 5.0,
        "HouseAge": 25,
        "AveRooms": 6.0,
        "AveBedrms": 1.1,
        "Population": 1200,
        "AveOccup": 3.0,
        "Latitude": 34.05,
        "Longitude": -118.25
    }]

    predictions = predictor.predict(new_data)

    print(f"Predicted price: ${predictions[0]:,.2f}")
