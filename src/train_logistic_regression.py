import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import MODELS_PATH, RANDOM_STATE
from src.data import load_reservas, split_reservas
from src.evaluation import evaluate_model
from src.preprocessing import build_preprocessor


def train_logistic_regression(X_train, y_train, random_state=RANDOM_STATE):
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", LogisticRegression(
            random_state=random_state,
            max_iter=1000,
        )),
    ])
    model.fit(X_train, y_train)
    return model


def main():
    X, y = load_reservas()
    X_train, X_test, y_train, y_test = split_reservas(X, y)

    model = train_logistic_regression(X_train, y_train)

    evaluate_model(
        y_test,
        model.predict(X_test),
        "Logistic Regression",
    )

    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    with open(MODELS_PATH / "logistic-regression.pkl", "wb") as file:
        pickle.dump(model, file)


if __name__ == "__main__":
    main()
