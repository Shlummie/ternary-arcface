"""InsightFace's 10 contiguous folds and training-fold threshold selection.

Threshold grid: squared L2 distance [0,4) with step .01; strict dist < t.
No PCA. Same-face scores are not tuned on the held-out fold. Standard
deviation is population std across folds, matching upstream np.std.
"""
import numpy as np


def normalize_embeddings(embeddings):
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2 or not np.isfinite(embeddings).all():
        raise ValueError("Expected finite N x D embeddings")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    if np.any(norms < 1e-12):
        raise ValueError("Zero embedding cannot be normalized")
    return embeddings / norms


def cosine_comparison(reference, candidate):
    if reference.shape != candidate.shape:
        raise ValueError("Embedding comparison shapes differ")
    cosines = np.sum(normalize_embeddings(reference.astype(np.float64)) * normalize_embeddings(candidate.astype(np.float64)), axis=1)
    cosines = np.clip(cosines, -1, 1)
    return {"count": len(cosines), "cosine_min": float(cosines.min()),
            "cosine_mean": float(cosines.mean()), "cosine_p01": float(np.quantile(cosines,.01)),
            "cosine_median": float(np.median(cosines)),
            "relative_l2_max": float(np.max(np.linalg.norm(reference-candidate,axis=1) / np.maximum(np.linalg.norm(reference,axis=1),1e-12))),
            "raw_absolute_error_max": float(np.max(np.abs(reference-candidate)))}


def evaluate_pairs(embeddings, labels, folds=10):
    embeddings = np.asarray(embeddings, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    if len(embeddings) != 2*len(labels) or len(labels) < folds:
        raise ValueError("Pair count and embeddings disagree")
    if not np.isfinite(embeddings).all() or not np.allclose(np.linalg.norm(embeddings,axis=1), 1, atol=1e-5):
        raise ValueError("Protocol requires finite L2-normalized embeddings")
    distances = np.sum((embeddings[0::2] - embeddings[1::2])**2, axis=1)
    thresholds = np.arange(0,4,0.01)
    predictions = distances[:,None] < thresholds[None,:]
    correct = predictions == labels[:,None]
    indices = np.arange(len(labels))
    scores, selected, fold_records = [], [], []
    for fold, test in enumerate(np.array_split(indices, folds)):
        train = np.setdiff1d(indices, test, assume_unique=True)
        best = int(np.argmax(correct[train].mean(axis=0)))
        threshold = float(thresholds[best])
        score = float(correct[test,best].mean())
        scores.append(score)
        selected.append(threshold)
        fold_records.append({"fold": fold, "test_start": int(test[0]), "test_end_exclusive": int(test[-1]+1),
                             "test_pairs": len(test), "positive_pairs": int(labels[test].sum()),
                             "threshold_squared_l2": threshold, "accuracy_percent": 100*score})
    return {"accuracy_percent": 100*float(np.mean(scores)), "std_percent": 100*float(np.std(scores,ddof=0)),
            "pair_count": len(labels), "fold_count": folds, "folds": fold_records,
            "protocol": "InsightFace 10 contiguous folds, training-fold threshold search; no PCA",
            "distance": "squared_l2_on_unit_embeddings", "threshold_grid": {"start":0,"stop_exclusive":4,"step":.01},
            "std_definition": "population standard deviation of fold accuracies"}
