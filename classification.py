import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics import precision_score, recall_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from booking_data import RESULTS
from features import SEED, normalization, split_bookings


def measures(actual, predicted):
    return {
        "Precision": precision_score(actual, predicted, zero_division=0),
        "Recall": recall_score(actual, predicted, zero_division=0),
        "F1": f1_score(actual, predicted, zero_division=0),
    }


def fit_and_measure(name, estimator, split, stage):
    x_train, x_test, y_train, y_test = split
    model = make_pipeline(normalization(), estimator)
    model.fit(x_train, y_train)
    rows = []
    for label, x, y in [("train", x_train, y_train), ("test", x_test, y_test)]:
        prediction = model.predict(x)
        tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
        rows.append({
            "Модель": name, "Выборка": label, **measures(y, prediction),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        pd.DataFrame({"Факт": y, "Прогноз": prediction}).to_csv(
            RESULTS / f"{stage}_{name}_{label}.csv", index_label="Индекс"
        )
    return rows


def main():
    RESULTS.mkdir(exist_ok=True)
    split = split_bookings()
    # Фиксируем случайность дерева, оставляя параметры модели по умолчанию.
    np.random.seed(SEED)
    rows = fit_and_measure("KNN", KNeighborsClassifier(), split, "base")
    rows += fit_and_measure("Tree", DecisionTreeClassifier(), split, "base")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "baseline_metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
