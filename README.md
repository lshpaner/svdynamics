<table>
<tr>
<td width="300" valign="middle">
<img src="https://raw.githubusercontent.com/lshpaner/svdynamics/refs/heads/main/assets/svd_logo.svg"
     width="280"
     alt="Support Vector Dynamics logo">
</td>
<td valign="middle">

[![PyPI](https://img.shields.io/pypi/v/svdynamics.svg)](https://pypi.org/project/svdynamics/)
[![Downloads](https://pepy.tech/badge/svdynamics)](https://pepy.tech/project/svdynamics)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/lshpaner/svdynamics/blob/main/LICENSE.MD)
[![Zenodo](https://zenodo.org/badge/DOI/10.5281/zenodo.23872830.svg)](https://doi.org/10.5281/zenodo.23872830)

Welcome to `svdynamics`! Support Vector Dynamics is a lightweight Python
library for building and using mixed (composite) kernels for support vector
machines, designed to integrate with scikit-learn. It provides a simple and
extensible interface for combining multiple kernel functions into a single
weighted kernel. Its estimators work inside scikit-learn pipelines,
cross-validation, grid search, and probability calibration (each covered by
the test suite); formal estimator-compliance checks (`check_estimator`) are not
yet complete.

`svdynamics` focuses on making kernel composition a first-class modeling primitive
for both classification and regression, without requiring any changes to the
underlying scikit-learn API.

</td>
</tr>
</table>

## Prerequisites

Before you install `svdynamics`, ensure your system meets the following requirements:

- `Python`: Version `3.8` or higher.

Additionally, `svdynamics` depends on the following packages, which will be
automatically installed:

- `numpy`: version `1.21` or higher
- `scikit-learn`: version `1.0` or higher

The test suite passes on both the minimum supported versions (Python 3.8,
NumPy 1.21, scikit-learn 1.0) and current releases.


## 💾 Installation

To install `svdynamics`, simply run the following command in your terminal:

```bash
pip install svdynamics
```


## Quick Start

```python
import numpy as np
from sklearn.datasets import make_classification
from svdynamics import CompositeKernel, SVDClassifier


X, y = make_classification(
    n_samples=300,
    n_features=10,
    random_state=0,
)

kernel = CompositeKernel(
    kernels=[
        ("rbf", {"gamma": 0.2}),
        ("linear", {}),
        ("poly", {"degree": 2, "coef0": 1.0}),
    ],
    weights=[0.6, 0.3, 0.1],
    normalize=True,
)

clf = SVDClassifier(
    C=1.0,
    kernel=kernel,
    probability=True,
    random_state=0,
)

clf.fit(X, y)

proba = clf.predict_proba(X[:5])
pred = clf.predict(X[:5])

print(proba)
print(pred)
```


## Adaptive kernel weights

`AdaptiveCompositeKernel` learns the kernel weights from the training data
using kernel-target alignment, instead of taking them as fixed inputs. It
supports binary classification; for regression or multiclass targets, use
`CompositeKernel` with fixed weights.

```python
from sklearn.datasets import make_circles
from svdynamics import AdaptiveCompositeKernel, SVDClassifier

X, y = make_circles(n_samples=300, noise=0.1, factor=0.4, random_state=0)

clf = SVDClassifier(
    kernel=AdaptiveCompositeKernel(
        kernels=["linear", ("rbf", {"gamma": 1.0}), ("poly", {"degree": 2})],
    ),
)
clf.fit(X, y)

# The kernel you pass in is left unchanged; the fitted copy is kernel_
print(clf.kernel_.weights_)     # learned mixture weights (sum to 1)
print(clf.kernel_.alignments_)  # alignment score of each base kernel
```

## Domain-adaptive kernel weights (experimental)

`DomainAdaptiveCompositeKernel` extends alignment-based kernel weighting
with a penalty for distribution discrepancy between two training domains.
It supports binary classification with exactly two source-domain labels,
for example, observations from two different institutions.

For each base kernel, the method computes kernel-target alignment and
biased squared maximum mean discrepancy (MMD) using the training kernel
matrix. Nonnegative alignment scores are divided by
`1 + penalty * relative_discrepancy`, where relative discrepancy is
the kernel's squared MMD divided by the largest squared MMD among the
candidate kernels (or zero when that maximum is negligible). Scores
are normalized to sum to one, with uniform weights as a fallback when
all scores are negligible. A penalty of zero recovers alignment-based
weighting; larger nonnegative penalties increase the relative influence
of domain discrepancy.

```python
import numpy as np
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler
from svdynamics import DomainAdaptiveCompositeKernel, SVDClassifier

X, y = make_classification(n_samples=300, n_features=10, random_state=42)
domains = np.repeat([0, 1], 150)
X[domains == 1, 0] += 2.0

scaler = StandardScaler().fit(X)
clf = SVDClassifier(
    kernel=DomainAdaptiveCompositeKernel(
        kernels=["linear", "rbf", "poly"],
        penalty=0.5,
    ),
    probability=True,
    random_state=42,
)
clf.fit(scaler.transform(X), y, domains=domains)

print(clf.kernel_.weights_)
print(clf.kernel_.alignments_)
print(clf.kernel_.discrepancies_)

# Predictions require features only, not domain labels.
X_new = np.random.RandomState(43).normal(size=(5, 10))
print(clf.predict(scaler.transform(X_new)))
```

Fit preprocessing and kernel weights using training data only. Domain
labels are required during fitting and are not needed during prediction.
Regression and multiclass classification are not supported by this kernel.

### Synthetic domain-generalization benchmark

Run from a source checkout:

```bash
python experiments/domain_shift.py
```

The benchmark trains on two synthetic source domains and evaluates on an
unseen third domain across 20 random seeds. With the default experimental
settings, the observed mean and sample standard deviation were:

| Model | Accuracy | ROC-AUC |
| --- | ---: | ---: |
| RBF | 0.7545 ± 0.0333 | 0.9060 ± 0.0270 |
| Adaptive composite | 0.7275 ± 0.0299 | 0.8652 ± 0.0333 |
| Domain-adaptive composite | 0.7307 ± 0.0309 | 0.8702 ± 0.0338 |

The domain-adaptive kernel modestly improved both mean metrics relative
to the unpenalized adaptive composite, but standard RBF performed best.
This is a heuristic, not a guarantee of domain invariance or improved
generalization. These results represent one synthetic setting and do not
establish statistical significance or real-world effectiveness.

Run `svdynamics.help()` for a package overview.

## Feature-group kernels

Each built-in kernel can operate on a subset of input columns using
zero-based integer indices. Groups may overlap; omitting `features`
uses all columns. This works with fixed, adaptive and domain-adaptive
composite kernels.

```python
kernel = DomainAdaptiveCompositeKernel(
    kernels=[
        ("rbf", {"features": [0, 1]}),
        ("rbf", {"features": [2]}),
        ("rbf", {"features": [3, 4]}),
    ],
    penalty=5.0,
)
# Fit SVDClassifier(kernel=kernel) with X, y and domains.
```

Run `python experiments/feature_group_shift.py` from a source checkout.
Across 20 synthetic seeds, group alignment achieved accuracy 0.8347 and
ROC-AUC 0.9206; domain-penalized group weighting at penalty 10 achieved
0.8637 and 0.9415, respectively. The mean nuisance weight fell from
0.3532 to 0.0529. Groups were predefined using the synthetic generator;
the penalty sweep is exploratory, not independent hyperparameter validation.

## 📄 Official Documentation

https://lshpaner.github.io/svdynamics


## 🌐 Authors' Website

1. [Leon Shpaner](https://www.leonshpaner.com)


## 📚 Citing `svdynamics`

Current release: `0.0.1a5`.

If you use `svdynamics` in your research or projects, please consider citing it.
The following citation refers to the previously archived Zenodo release.

```bibtex
@software{shpaner_2026_23872830,
  author       = {Shpaner, Leonid},
  title        = {{svdynamics: Support Vector Dynamics}},
  year         = 2026,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.23872830},
  url          = {https://doi.org/10.5281/zenodo.23872830}
}
```


## ⚖️ License

`svdynamics` is distributed under the MIT License. See
[LICENSE](https://github.com/lshpaner/svdynamics/blob/main/LICENSE.MD)
for more information.

--------