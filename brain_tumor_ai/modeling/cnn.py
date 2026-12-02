"""Small CNN trained from scratch on CPU, with an optional plane input."""

import numpy as np
import tensorflow as tf
from tensorflow import keras


def build_cnn(n_classes: int, size: int = 128, extra: int = 0, learning_rate: float = 0.001):
    image = keras.Input((size, size, 1), name="image")
    x = image
    for filters in (16, 32, 64, 128):
        x = keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = keras.layers.BatchNormalization()(x)
        x = keras.layers.ReLU()(x)
        x = keras.layers.MaxPooling2D()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    inputs = [image]
    if extra:
        side = keras.Input((extra,), name="plane")
        inputs.append(side)
        x = keras.layers.Concatenate()([x, side])
    x = keras.layers.Dense(64, activation="relu")(x)
    x = keras.layers.Dropout(0.3)(x)
    out = keras.layers.Dense(n_classes, activation="softmax")(x)
    model = keras.Model(inputs if extra else image, out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def set_seed(seed: int) -> None:
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def fit(model, x_train, y_train, x_val, y_val, *, batch_size, max_epochs, patience):
    """Train on the training arrays and keep the weights with the lowest validation loss."""
    stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=batch_size,
        epochs=max_epochs,
        callbacks=[stop],
        verbose=0,
    )
    return {k: np.asarray(v) for k, v in history.history.items()}
