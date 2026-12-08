
from tensorflow import keras


def build_mlp(input_dim, cfg):

    model = keras.Sequential()

    model.add(keras.Input(shape=(input_dim,)))

    # Hidden layers
    for _ in range(cfg["n_hidden"]):

        model.add(keras.layers.Dense(
            units=cfg["n_neurons"],
            activation="relu",
            kernel_regularizer=keras.regularizers.l2(
                cfg["l2_lambda"]
            )
        ))

        if cfg["dropout_rate"] > 0:
            model.add(
                keras.layers.Dropout(cfg["dropout_rate"])
            )

    # Output layer
    model.add(keras.layers.Dense(1))

    # Optimizer
    lr = cfg["learning_rate"]

    optimizers = {
        "Adam": lambda: keras.optimizers.Adam(
            learning_rate=lr
        ),
        "RMSProp": lambda: keras.optimizers.RMSprop(
            learning_rate=lr
        ),
        "SGD": lambda: keras.optimizers.SGD(
            learning_rate=lr
        ),
        "SGD_momentum": lambda: keras.optimizers.SGD(
            learning_rate=lr,
            momentum=0.9
        )
    }

    optimizer = optimizers[cfg["optimizer_name"]]()

    # Loss function
    losses = {
        "MSE": keras.losses.MeanSquaredError(),
        "MAE": keras.losses.MeanAbsoluteError(),
        "Huber": keras.losses.Huber()
    }

    # Compilation
    model.compile(
        optimizer=optimizer,
        loss=losses[cfg["loss"]],
        metrics=["mae"]
    )

    return model

if __name__ == "__main__":

    import json
    from pathlib import Path

    from src.preprocessing import (
        load_dataset,
        split_data,
        make_preprocessor
    )

    config = json.loads(
        Path("artifacts/config.json").read_text()
    )

    cfg = config["model"]

    X, y = load_dataset()

    X_train, _, _, y_train, _, _ = split_data(X, y)

    pp = make_preprocessor()

    A = pp.fit_transform(X_train, y_train)

    model = build_mlp(A.shape[1], cfg)

    model.summary()
