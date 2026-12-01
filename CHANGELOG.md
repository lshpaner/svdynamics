# Changelog

## 0.0.1a5

- Add positional feature subsets to built-in composite kernel specifications.
- Add 16 feature-group tests and include them in default pytest discovery.
- Add a reproducible feature-group domain-shift benchmark with exploratory penalty sweep and paired intervals.

## 0.0.1a4

- Add experimental `DomainAdaptiveCompositeKernel` for binary classification with two training domains.
- Add biased squared MMD discrepancy and domain-penalized alignment weighting utilities.
- Support optional `domains` in `SVDClassifier.fit`; require them for domain-adaptive kernels.
- Export the new kernel from the public package API.
- Add 35 tests for discrepancy, weighting, kernel behavior, and classifier integration.
- Add a reproducible synthetic domain-generalization benchmark and README example.

The domain-adaptive weighting heuristic does not guarantee improved generalization. Regression and multiclass classification are not supported by the new kernel.
