import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from src.config import MODELS_PATH, RANDOM_STATE
from src.data import load_reservas, split_reservas
from src.evaluation import evaluate_model
from src.preprocessing import build_preprocessor


def train_random_forest(X_train, y_train, random_state=RANDOM_STATE):
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            n_jobs=-1,
        )),
    ])
    model.fit(X_train, y_train)
    return model


def main():
    X, y = load_reservas()
    X_train, X_test, y_train, y_test = split_reservas(X, y)

    model = train_random_forest(X_train, y_train)

    evaluate_model(
        y_test,
        model.predict(X_test),
        "Random Forest",
    )

    MODELS_PATH.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODELS_PATH / "random-forest.joblib", compress=3)


if __name__ == "__main__":
    main()
