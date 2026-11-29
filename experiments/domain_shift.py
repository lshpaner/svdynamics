"""Compare SVM kernels on an unseen synthetic domain.

Run with: python experiments/domain_shift.py
All scaling and kernel weight estimation use source samples only.
"""
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from svdynamics import (
    AdaptiveCompositeKernel,
    DomainAdaptiveCompositeKernel,
    SVDClassifier,
)


def make_domain(rng, n, shift, shortcut):
    signal = rng.normal(size=(n, 2))
    y = (signal[:, 0] + 0.5 * signal[:, 1] ** 2
         + rng.normal(scale=0.5, size=n) > 0.3).astype(int)
    nuisance = shift + shortcut * (2 * y - 1) + rng.normal(size=n)
    X = np.column_stack((signal, nuisance, rng.normal(size=(n, 2))))
    return X, y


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
    kernels = ["linear", "rbf", "poly"]
    models = {
        "rbf": SVDClassifier(kernel="rbf"),
        "adaptive": SVDClassifier(kernel=AdaptiveCompositeKernel(kernels=kernels)),
        "domain_adaptive": SVDClassifier(
            kernel=DomainAdaptiveCompositeKernel(kernels=kernels, penalty=0.5)
        ),
    }
    results = {}
    for name, model in models.items():
        if name == "domain_adaptive":
            model.fit(X, y, domains=domains)
        else:
            model.fit(X, y)
        results[name] = (
            accuracy_score(yt, model.predict(Xt)),
            roc_auc_score(yt, model.decision_function(Xt)),
        )
    return results, models["adaptive"].kernel_.weights_, models["domain_adaptive"].kernel_.weights_


def main():
    runs = [run(seed) for seed in range(20)]
    print("Unseen-domain performance across 20 independent seeds")
    print("Model                 Accuracy (mean +/- SD)   ROC-AUC (mean +/- SD)")
    for name in runs[0][0]:
        values = np.asarray([result[0][name] for result in runs])
        mean, sd = values.mean(axis=0), values.std(axis=0, ddof=1)
        print(f"{name:21s} {mean[0]:.4f} +/- {sd[0]:.4f}         "
              f"{mean[1]:.4f} +/- {sd[1]:.4f}")
    delta = np.asarray([r[0]["domain_adaptive"] for r in runs]) - np.asarray(
        [r[0]["adaptive"] for r in runs]
    )
    print("Mean paired difference (domain adaptive - adaptive):", delta.mean(axis=0))
    print("Kernel order: linear, rbf, poly")
    print("Mean adaptive weights:", np.mean([r[1] for r in runs], axis=0))
    print("Mean domain-adaptive weights:", np.mean([r[2] for r in runs], axis=0))


if __name__ == "__main__":
    main()
