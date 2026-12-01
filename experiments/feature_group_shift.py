"""Compare feature-group weighting on the original synthetic shift.

Run: python experiments/feature_group_shift.py
Feature groups are known from the synthetic generator, not learned.
Penalty values are exploratory, not selected using the held-out domain.
"""
from functools import partial

import numpy as np
from scipy.stats import t
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.preprocessing import StandardScaler

from domain_shift import make_domain
from svdynamics import (
    AdaptiveCompositeKernel,
    CompositeKernel,
    DomainAdaptiveCompositeKernel,
    SVDClassifier,
)

PENALTIES = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0)
GROUPS = {"signal": (0, 1), "nuisance": (2,), "noise": (3, 4)}


def group_rbf(X, Y, columns):
    return rbf_kernel(X[:, columns], Y[:, columns], gamma=1.0 / len(columns))


def run(seed):
    rng = np.random.RandomState(seed)
    Xa, ya = make_domain(rng, 150, -2.0, 1.5)
    Xb, yb = make_domain(rng, 150, 2.0, 0.5)
    Xt, yt = make_domain(rng, 300, 4.0, -1.5)
    X = np.vstack((Xa, Xb))
    y = np.concatenate((ya, yb))
    domains = np.repeat([0, 1], 150)
    scaler = StandardScaler().fit(X)
    X, Xt = scaler.transform(X), scaler.transform(Xt)
    groups = [partial(group_rbf, columns=c) for c in GROUPS.values()]
    full = ["linear", "rbf", "poly"]
    models = {
        "rbf": SVDClassifier(kernel="rbf"),
        "full_alignment": SVDClassifier(kernel=AdaptiveCompositeKernel(kernels=full)),
        "full_domain_0.5": SVDClassifier(
            kernel=DomainAdaptiveCompositeKernel(kernels=full, penalty=0.5)
        ),
        "group_uniform": SVDClassifier(kernel=CompositeKernel(kernels=groups)),
        "group_alignment": SVDClassifier(kernel=AdaptiveCompositeKernel(kernels=groups)),
        "oracle_signal": SVDClassifier(kernel=CompositeKernel(kernels=[groups[0]])),
    }
    for penalty in PENALTIES:
        models[f"group_domain_{penalty:g}"] = SVDClassifier(
            kernel=DomainAdaptiveCompositeKernel(kernels=groups, penalty=penalty)
        )
    metrics, weights = {}, {}
    for name, model in models.items():
        if isinstance(model.kernel, DomainAdaptiveCompositeKernel):
            model.fit(X, y, domains=domains)
        else:
            model.fit(X, y)
        metrics[name] = [
            accuracy_score(yt, model.predict(Xt)),
            roc_auc_score(yt, model.decision_function(Xt)),
        ]
        if name.startswith("group_"):
            weights[name] = model.kernel_.normalized_weights
    np.testing.assert_allclose(weights["group_domain_0"], weights["group_alignment"])
    return metrics, weights


def main():
    runs = [run(seed) for seed in range(20)]
    baseline = np.array([r[0]["group_alignment"] for r in runs])
    print("Unseen-domain results: 20 paired seeds")
    print("Model                    Accuracy mean +/- SD   AUC mean +/- SD")
    for name in runs[0][0]:
        values = np.array([r[0][name] for r in runs])
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        print(f"{name:24s} {mean[0]:.4f} +/- {sd[0]:.4f}       "
              f"{mean[1]:.4f} +/- {sd[1]:.4f}")
    print("\nMean group weights (signal, nuisance, noise)")
    for name in runs[0][1]:
        print(name, np.round(np.mean([r[1][name] for r in runs], axis=0), 4))
    print("\nPaired differences vs group_alignment (pointwise 95% t intervals)")
    for penalty in PENALTIES:
        name = f"group_domain_{penalty:g}"
        delta = np.array([r[0][name] for r in runs]) - baseline
        mean = delta.mean(axis=0)
        half = t.ppf(0.975, len(runs)-1) * delta.std(axis=0, ddof=1) / np.sqrt(len(runs))
        print(f"{name:24s} accuracy {mean[0]:+.4f} [{mean[0]-half[0]:+.4f}, "
              f"{mean[0]+half[0]:+.4f}]  AUC {mean[1]:+.4f} "
              f"[{mean[1]-half[1]:+.4f}, {mean[1]+half[1]:+.4f}]")


if __name__ == "__main__":
    main()
