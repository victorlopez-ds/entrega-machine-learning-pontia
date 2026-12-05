import pickle

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import MODELS_PATH, RANDOM_STATE
from src.data import load_reservas, split_reservas
from src.evaluation import evaluate_model
from src.preprocessing import build_preprocessor


def train_decision_tree(X_train, y_train, random_state=RANDOM_STATE):
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", DecisionTreeClassifier(random_state=random_state)),
    ])
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train, random_state=RANDOM_STATE):
    model = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", XGBClassifier(
            random_state=random_state,
            eval_metric="logloss",
        )),
    ])
    model.fit(X_train, y_train)
    return model


def save_model(model, filename):
    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    with open(MODELS_PATH / filename, "wb") as file:
        pickle.dump(model, file)


def main():
    X, y = load_reservas()
    X_train, X_test, y_train, y_test = split_reservas(X, y)

    dt_model = train_decision_tree(X_train, y_train)
    xgb_model = train_xgboost(X_train, y_train)

    evaluate_model(y_test, dt_model.predict(X_test), "Decision Tree")
    evaluate_model(y_test, xgb_model.predict(X_test), "XGBoost")

    save_model(dt_model, "decision-tree.pkl")
    save_model(xgb_model, "xgboost.pkl")


if __name__ == "__main__":
    main()