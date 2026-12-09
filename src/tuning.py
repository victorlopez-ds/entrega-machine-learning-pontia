from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from src.config import RANDOM_STATE


def tune(pipeline, params, X, y, n_iter, search_size=None, scoring="roc_auc"):
    if search_size and search_size < len(X):
        idx = X.sample(search_size, random_state=RANDOM_STATE).index
        X, y = X.loc[idx], y.loc[idx]
    search = RandomizedSearchCV(
        pipeline,
        params,
        n_iter=n_iter,
        scoring=scoring,
        cv=StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
    )
    search.fit(X, y)
    return search
