from sklearn.linear_model import LogisticRegression
from data_preprocessing import load_data
from evaluation import evaluate


def main():
    d = load_data()
    tasks = [
        ("LOGISTIC", "yb", "binary"),
        ("SOFTMAX", "ym", "macro"),
    ]
    for title, key, average in tasks:
        model = LogisticRegression(max_iter=2000).fit(d["X_train"], d[f"{key}_train"])
        print(f" {title} SCIKIT-LEARN")
        evaluate(d[f"{key}_test"], model.predict(d["X_test"]), average=average)


if __name__ == "__main__":
    main()
