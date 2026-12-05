import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import OUTPUTS_PATH


def evaluate_model(y_test, y_pred, model_name):
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    print(f"--- {model_name} ---")
    print(f"Accuracy:  {accuracy:.2f}")
    print(f"Precision: {precision:.2f}")
    print(f"Recall:    {recall:.2f}")
    print(f"F1-score:  {f1:.2f}")

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No cancelada", "Cancelada"],
        yticklabels=["No cancelada", "Cancelada"],
    )
    plt.xlabel("Predicción")
    plt.ylabel("Valor real")
    plt.title(f"Matriz de confusión - {model_name}")
    plt.tight_layout()

    OUTPUTS_PATH.mkdir(parents=True, exist_ok=True)
    slug = model_name.strip().lower().replace(" ", "-")
    figure_path = OUTPUTS_PATH / f"confusion-matrix-{slug}.png"
    plt.savefig(figure_path, dpi=150, bbox_inches="tight")
    print(f"Gráfica guardada en {figure_path}")

    if plt.get_backend().lower() == "agg":
        plt.close()
    else:
        plt.show()

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "figure": figure_path,
    }