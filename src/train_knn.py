import json
import pickle
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from src.config import MODELS_PATH, OUTPUTS_PATH
from src.data import load_reservas, split_reservas
from src.evaluation import evaluate_model
from src.preprocessing import build_preprocessor
from src.tuning import tune

PARAM_DISTRIBUTIONS = {
    "classifier__n_neighbors": [5, 11, 21, 31, 51],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1, 2],
}


def build_knn():
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", KNeighborsClassifier(n_jobs=-1)),
    ])


def train_knn(X_train, y_train, n_iter=8, search_size=20000):
    search = tune(build_knn(), PARAM_DISTRIBUTIONS, X_train, y_train,
                  n_iter, search_size)
    print(f"Mejores parámetros kNN: {search.best_params_} "
          f"(AUC CV={search.best_score_:.3f})")
    model = build_knn().set_params(**search.best_params_)
    model.fit(X_train, y_train)
    return model, search.best_params_


def save_model(model, filename):
    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    with open(MODELS_PATH / filename, "wb") as file:
        pickle.dump(model, file)


def main():
    X, y = load_reservas()
    X_train, X_test, y_train, y_test = split_reservas(X, y)

    model, best_params = train_knn(X_train, y_train)
    metrics = evaluate_model(
        y_test, model.predict(X_test), "kNN",
        y_score=model.predict_proba(X_test)[:, 1],
    )
    save_model(model, "knn.pkl")

    OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
    result = {k: v for k, v in metrics.items() if k != "figure"}
    result["best_params"] = {k: v if isinstance(v, str) else float(v)
                             for k, v in best_params.items()}
    (OUTPUTS_PATH / "metrics-knn.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
