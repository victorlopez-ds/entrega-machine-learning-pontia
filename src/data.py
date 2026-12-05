import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import COLUMNS_TO_DROP, DATA_PATH, RANDOM_STATE, TARGET, TEST_SIZE


def load_reservas(path=DATA_PATH):
    reservas = pd.read_csv(path)
    y = reservas[TARGET]
    X = reservas.drop(columns=[TARGET, *COLUMNS_TO_DROP])
    return X, y


def split_reservas(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )