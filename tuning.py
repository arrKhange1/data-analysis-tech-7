import pandas as pd
from matplotlib.figure import Figure
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from booking_data import RESULTS
from classification import fit_and_measure
from features import SEED, normalization, split_bookings


METRICS = ("precision", "recall", "f1")


def draw_scores(name, parameter, values, best):
    figure = Figure(figsize=(7.9, 3.45), layout="constrained")
    axis = figure.subplots()
    for metric, label in zip(METRICS, ("Precision", "Recall", "F1")):
        axis.plot(values[parameter], values[metric], label=label, linewidth=1.6)
    axis.axvline(best, color="#666666", linestyle="--", label=f"Выбрано {best}")
    label = "Число соседей k" if name == "KNN" else "Максимальная глубина"
    axis.set(xlabel=label, ylabel="Среднее по 5 разбиениям", ylim=(0, 1))
    axis.grid(alpha=0.23)
    axis.legend(ncol=2, loc="lower right")
    figure.savefig(RESULTS / f"tuning_{name}.png", dpi=190)


def search(name, estimator, parameter, candidates, split):
    x_train, _, y_train, _ = split
    pipeline = make_pipeline(normalization(), estimator)
    model_step = pipeline.steps[-1][0]
    key = f"{model_step}__{parameter}"
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    searcher = GridSearchCV(
        pipeline, {key: list(candidates)}, scoring=METRICS, refit="f1", cv=folds,
    )
    searcher.fit(x_train, y_train)
    cv = searcher.cv_results_
    values = pd.DataFrame({parameter: cv[f"param_{key}"]})
    for metric in METRICS:
        values[metric] = cv[f"mean_test_{metric}"]
    best = searcher.best_params_[key]
    values.to_csv(RESULTS / f"tuning_{name}.csv", index=False)
    draw_scores(name, parameter, values, best)
    print(f"{name}: {parameter} = {best}, F1 на CV = {searcher.best_score_:.4f}")
    chosen = searcher.best_estimator_.named_steps[model_step]
    return fit_and_measure(name, chosen, split, "tuned")


def main():
    RESULTS.mkdir(exist_ok=True)
    split = split_bookings()
    knn = KNeighborsClassifier()
    rows = search("KNN", knn, "n_neighbors", range(1, 41), split)
    tree = DecisionTreeClassifier(random_state=SEED)
    rows += search("Tree", tree, "max_depth", range(2, 41), split)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS / "tuned_metrics.csv", index=False)
    print(metrics.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
