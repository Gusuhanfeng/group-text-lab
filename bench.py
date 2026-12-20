"""Compare text classifiers on identical group-disjoint folds."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def demo():
    return [(f"batch {i} {word} {i % 3}", label, str(i))
            for i in range(15)
            for label, word in zip("abc", ["red apple", "green pear", "blue plum"])]


def read_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [(r["text"], r["label"], r["group"]) for r in csv.DictReader(stream)]


def model(token, classifier, c):
    vector = TfidfVectorizer(analyzer=token, ngram_range=(3, 5) if token == "char" else (1, 2),
                             sublinear_tf=True, max_features=60000)
    head = {"svm": LinearSVC, "logistic": LogisticRegression}[classifier]
    return make_pipeline(vector, head(C=c, max_iter=3000, random_state=42))


def evaluate(rows, folds=5, workers=2):
    if not rows or any(not x or not x.strip() for row in rows for x in row):
        raise ValueError("Empty data or field")
    text, labels, groups = map(np.asarray, zip(*rows))
    if len(set(labels)) < 2 or not 2 <= folds <= len(set(groups)) or workers < 1:
        raise ValueError("Check number of classes, groups, folds and workers")
    splits = list(GroupKFold(folds).split(text, labels, groups))
    for train, test in splits:
        if set(groups[train]) & set(groups[test]) or set(labels[train]) != set(labels):
            raise ValueError("Group overlap or missing training class")
    def run(config):
        pred = np.empty_like(labels)
        for train, test in splits:
            pipeline = model(*config)
            pipeline.fit(text[train], labels[train])
            pred[test] = pipeline.predict(text[test])
        return dict(config=config, balanced_accuracy=float(balanced_accuracy_score(labels, pred)))
    grid = [(t, h, c) for t in ("word", "char")
            for h in ("svm", "logistic") for c in (.25, 1., 4.)]
    with threadpool_limits(1), ThreadPoolExecutor(max_workers=workers) as pool:
        return sorted(pool.map(run, grid), key=lambda r: -r["balanced_accuracy"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="runs/scores.json")
    args = parser.parse_args()
    rows = read_rows(args.csv) if args.csv else demo()
    scores = evaluate(rows, args.folds, args.workers)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = dict(synthetic=not args.csv, rows=len(rows), folds=args.folds, scores=scores)
    with dest.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2)
    print(result["synthetic"], scores[0], dest)
