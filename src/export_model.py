import numpy as np

from pathlib import Path
from tensorflow import keras

ART = Path("artifacts/retrained")

model = keras.models.load_model(
    ART / "model.keras",
    compile=False
)

(ART / "architecture.json").write_text(
    model.to_json(),
    encoding="utf-8"
)

np.savez(
    ART / "weights.npz",
    *model.get_weights()
)

# Vérifier que le modèle reconstruit
# donne les mêmes prédictions

restored = keras.models.model_from_json(
    model.to_json()
)

restored.set_weights(model.get_weights())

X = np.ones(
    (5, model.input_shape[-1]),
    dtype=np.float32
)

np.testing.assert_allclose(
    model.predict(X, verbose=0),
    restored.predict(X, verbose=0),
    rtol=1e-5,
    atol=1e-6
)

print("Export OK")
print("Predictions identiques")