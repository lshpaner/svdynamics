import numpy as np
import pytest
from sklearn.metrics.pairwise import (
    linear_kernel, rbf_kernel, polynomial_kernel, sigmoid_kernel,
)

from svdynamics import (
    CompositeKernel, AdaptiveCompositeKernel,
    DomainAdaptiveCompositeKernel, SVDClassifier,
)


@pytest.mark.parametrize("kind,fn", [
    ("linear", linear_kernel), ("rbf", rbf_kernel),
    ("poly", polynomial_kernel), ("sigmoid", sigmoid_kernel),
])
def test_subset_matches_pairwise(kind, fn):
    X = np.random.RandomState(0).normal(size=(12, 4))
    Y = X[:3]
    k = CompositeKernel(kernels=[(kind, {"features": [2, 0]})], normalize=False)
    np.testing.assert_allclose(k(X, Y), fn(X[:, [2, 0]], Y[:, [2, 0]]))


@pytest.mark.parametrize("features", [[], [-1], [0, 0], [1.5], [True], [[0]], "0", None])
def test_invalid_features(features):
    with pytest.raises(ValueError, match="features"):
        CompositeKernel(kernels=[("rbf", {"features": features})])


def test_out_of_range():
    k = CompositeKernel(kernels=[("rbf", {"features": [3]})])
    with pytest.raises(ValueError, match="out-of-range"):
        k.fit_scales(np.ones((4, 3)))


@pytest.mark.parametrize("cls", [CompositeKernel, AdaptiveCompositeKernel, DomainAdaptiveCompositeKernel])
def test_classifier_matches_callable(cls):
    rng = np.random.RandomState(42)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    domains = np.repeat([0, 1], 20)
    specs = [("rbf", {"features": [0, 1], "gamma": 0.5}),
             ("rbf", {"features": [1, 2]})]
    funcs = [lambda X, Y: rbf_kernel(X[:, [0, 1]], Y[:, [0, 1]], gamma=0.5),
             lambda X, Y: rbf_kernel(X[:, [1, 2]], Y[:, [1, 2]])]
    a = SVDClassifier(kernel=cls(kernels=specs))
    b = SVDClassifier(kernel=cls(kernels=funcs))
    kwargs = {"domains": domains} if cls is DomainAdaptiveCompositeKernel else {}
    a.fit(X, y, **kwargs)
    b.fit(X, y, **kwargs)
    np.testing.assert_allclose(a.kernel_.normalized_weights, b.kernel_.normalized_weights)
    np.testing.assert_allclose(a.decision_function(X), b.decision_function(X))
