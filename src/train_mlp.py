import pickle

import tensorflow as tf
from tensorflow import keras

from src.config import MODELS_PATH, RANDOM_STATE
from src.data import load_reservas, split_reservas
from src.evaluation import evaluate_model
from src.preprocessing import build_preprocessor


def train_mlp(X_train, y_train, random_state=RANDOM_STATE):
    tf.random.set_seed(random_state)
    preprocessor = build_preprocessor()
    X_train_prep = preprocessor.fit_transform(X_train)

    model = keras.Sequential([
        keras.layers.Input(shape=(X_train_prep.shape[1],)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(
        X_train_prep,
        y_train,
        validation_split=0.1,
        epochs=20,
        batch_size=256,
    )
    return preprocessor, model


def save_mlp(preprocessor, model):
    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    with open(MODELS_PATH / "mlp-preprocessor.pkl", "wb") as file:
        pickle.dump(preprocessor, file)
    model.save(MODELS_PATH / "mlp.keras")


def main():
    X, y = load_reservas()
    X_train, X_test, y_train, y_test = split_reservas(X, y)

    preprocessor, model = train_mlp(X_train, y_train)
    X_test_prep = preprocessor.transform(X_test)
    y_pred = (model.predict(X_test_prep).ravel() >= 0.5).astype(int)

    evaluate_model(y_test, y_pred, "MLP")
    save_mlp(preprocessor, model)


if __name__ == "__main__":
    main()