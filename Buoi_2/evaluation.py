from sklearn.metrics import precision_recall_fscore_support


def danh_gia(y_that, y_du_doan, ten_lop):
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_that, y_du_doan,
        labels=list(range(len(ten_lop))),
        average=None,
        zero_division=0
    )

    print(f"{'Lớp':<16} {'Precision':>10} {'Recall':>10} {'F1-score':>10}")
    for ten, p, r, f in zip(ten_lop, precision, recall, f1):
        print(f"{ten:<16} {p:10.4f} {r:10.4f} {f:10.4f}")
