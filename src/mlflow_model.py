import json
import joblib
import numpy as np
import mlflow

from tensorflow import keras

class HousingMLflowModel(mlflow.pyfunc.PythonModel):

    def load_context(self, context):

        self.pp = joblib.load(
            context.artifacts["preprocessor"]
        )

        with open(
            context.artifacts["architecture"],
            encoding="utf-8"
        ) as f:

            self.model = keras.models.model_from_json(
                f.read()
            )

        with np.load(
            context.artifacts["weights"],
            allow_pickle=False
        ) as data:

            weights = [
                data[f"arr_{i}"]
                for i in range(len(data.files))
            ]

        self.model.set_weights(weights)

        with open(context.artifacts["config"]) as f:
            self.config = json.load(f)

    def predict(self, context, model_input, params=None):

        X = model_input[self.config["features"]]

        X_processed = self.pp.transform(X)

        log_predictions = self.model.predict(
            X_processed,
            verbose=0
        )

        predictions = np.expm1(
            log_predictions.ravel()
        )

        predictions = np.maximum(predictions, 0)

        return predictions * self.config["target_unit_usd"]

mlflow.models.set_model(HousingMLflowModel())