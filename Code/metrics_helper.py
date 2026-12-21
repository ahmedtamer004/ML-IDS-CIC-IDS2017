from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


def evaluate_predictions(y_true, y_pred):
    """
    Computes evaluation metrics for both Binary and Multi-class classification.
    Returns percentages (0-100) for all scalar metrics + the confusion matrix.
    """
    is_binary = len(set(y_true) | set(y_pred)) <= 2
    avg = "binary" if is_binary else "macro"

    return {
        "micro_f1": round(f1_score(y_true, y_pred, average="micro", zero_division=0) * 100.0, 2),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro", zero_division=0) * 100.0, 2),
        "precision": round(precision_score(y_true, y_pred, average=avg, zero_division=0) * 100.0, 2),
        "recall": round(recall_score(y_true, y_pred, average=avg, zero_division=0) * 100.0, 2),
        "accuracy": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "confusion_matrix": confusion_matrix(y_true, y_pred),
    }