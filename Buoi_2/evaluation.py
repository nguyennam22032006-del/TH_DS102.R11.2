from sklearn.metrics import precision_score, recall_score, f1_score


def evaluate(y, y_hat, average="binary") -> None:
    precision = precision_score(y, y_hat, average=average, zero_division=0)
    recall = recall_score(y, y_hat, average=average, zero_division=0)
    f1 = f1_score(y, y_hat, average=average, zero_division=0)

    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")
