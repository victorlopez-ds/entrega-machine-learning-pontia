import json
import pickle
from scipy.stats import loguniform
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from src.config import MODELS_PATH, OUTPUTS_PATH, RANDOM_STATE
from src.data import load_reservas, split_reservas
from src.evaluation import evaluate_model
from src.preprocessing import build_preprocessor
from src.tuning import tune

PARAM_DISTRIBUTIONS = {
    "classifier__C": loguniform(0.1, 20),
    "classifier__gamma": loguniform(1e-3, 1e-1),
}


def build_svm():
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", SVC(kernel="rbf", cache_size=1000,
                           random_state=RANDOM_STATE)),
    ])


def train_svm(X_train, y_train, n_iter=8, search_size=12000):
    search = tune(build_svm(), PARAM_DISTRIBUTIONS, X_train, y_train,
                  n_iter, search_size)
    print(f"Mejores parámetros SVM: {search.best_params_} "
          f"(AUC CV={search.best_score_:.3f})")
    model = build_svm().set_params(**search.best_params_)
    model.fit(X_train, y_train)
    return model, search.best_params_


def save_model(model, filename):
    MODELS_PATH.mkdir(parents=True, exist_ok=True)
    with open(MODELS_PATH / filename, "wb") as file:
        pickle.dump(model, file)


def main():
    X, y = load_reservas()
    X_train, X_test, y_train, y_test = split_reservas(X, y)

    model, best_params = train_svm(X_train, y_train)
    metrics = evaluate_model(
        y_test, model.predict(X_test), "SVM",
        y_score=model.decision_function(X_test),
    )
    save_model(model, "svm.pkl")

    OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
    result = {k: v for k, v in metrics.items() if k != "figure"}
    result["best_params"] = {k: v if isinstance(v, str) else float(v)
                             for k, v in best_params.items()}
    (OUTPUTS_PATH / "metrics-svm.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
