"""Tests for domain-aware classifier fitting."""
import numpy as np
import pytest
from sklearn.base import clone
from svdynamics.kernels import DomainAdaptiveCompositeKernel
from svdynamics.svm import SVDClassifier, SVDRegressor


@pytest.fixture
def data():
    X = np.random.RandomState(42).randn(100, 4)
    y = (X[:, 0] > 0).astype(int)
    return X, y, np.repeat([0, 1], 50)


def test_classifier_fits_and_predicts(data):
    X, y, domains = data
    kernel = DomainAdaptiveCompositeKernel(kernels=["linear", "rbf", "poly"])
    model = SVDClassifier(kernel=kernel, probability=True, random_state=42)
    assert model.fit(X, y, domains=domains) is model
    assert model.kernel_ is not kernel
    assert not hasattr(kernel, "alignments_")
    assert model.kernel_.weights_.sum() == pytest.approx(1.0)
    assert model.predict(X[:5]).shape == (5,)
    assert model.decision_function(X[:5]).shape == (5,)
    assert model.predict_proba(X[:5]).shape == (5, 2)
    np.testing.assert_array_equal(
        model.predict(X[:5]),
        np.concatenate([model.predict(X[i:i+1]) for i in range(5)]),
    )


def test_classifier_requires_domains(data):
    X, y, _ = data
    model = SVDClassifier(kernel=DomainAdaptiveCompositeKernel(kernels=["rbf"]))
    with pytest.raises(ValueError, match="domains are required"):
        model.fit(X, y)


def test_standard_classifier_rejects_unused_domains(data):
    X, y, domains = data
    with pytest.raises(ValueError, match="only supported"):
        SVDClassifier().fit(X, y, domains=domains)


def test_classifier_rejects_mismatched_domains(data):
    X, y, domains = data
    model = SVDClassifier(kernel=DomainAdaptiveCompositeKernel(kernels=["rbf"]))
    with pytest.raises(ValueError, match="same number"):
        model.fit(X, y, domains=domains[:-1])


def test_clone_and_refit(data):
    X, y, domains = data
    model = SVDClassifier(kernel=DomainAdaptiveCompositeKernel(kernels=["linear", "rbf"]))
    cloned = clone(model)
    cloned.fit(X, y, domains=domains)
    cloned.fit(X, y, domains=domains[::-1])
    assert cloned.predict(X[:3]).shape == (3,)


def test_regressor_rejects_domain_adaptive_kernel(data):
    X, y, _ = data
    model = SVDRegressor(kernel=DomainAdaptiveCompositeKernel(kernels=["rbf"]))
    with pytest.raises(TypeError, match="not supported for regression"):
        model.fit(X, y)
