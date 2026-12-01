Domain-adaptive composite kernels
=================================

Introduced in version 0.0.1a4, this experimental kernel learns weights
from binary targets and exactly two labeled training domains.

Method
------

For each normalized training Gram matrix, compute kernel-target alignment
:math:`A_i` and biased squared maximum mean discrepancy:

.. math::

   D_i = \operatorname{mean}(K_{AA}) + \operatorname{mean}(K_{BB})
         - 2\operatorname{mean}(K_{AB})

The estimator includes diagonal entries and assumes positive semidefinite
kernels. Negative numerical results are clipped to zero.

Relative discrepancies are :math:`d_i=D_i/\max_j D_j`, or zero if the
maximum is no greater than the numerical tolerance. The scores are

.. math::

   s_i = \frac{\max(0,A_i)}{1+\lambda d_i},
   \qquad w_i = \frac{s_i}{\sum_j s_j}.

Uniform weights are used when the score sum is negligible.
The nonnegative penalty :math:`\lambda` defaults to 0.5. Zero penalty
recovers alignment-based weighting. Relative discrepancies depend on
the candidate kernel set.

Example
-------

.. code-block:: python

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
           kernels=["linear", "rbf", "poly"], penalty=0.5
       )
   )
   clf.fit(scaler.transform(X), y, domains=domains)
   print(clf.kernel_.weights_)
   print(clf.kernel_.alignments_)
   print(clf.kernel_.discrepancies_)

   X_new = np.random.RandomState(43).normal(size=(5, 10))
   print(clf.predict(scaler.transform(X_new)))

Domain labels are required only during fitting. Fit preprocessing and
kernel weights on training observations only. Regression and multiclass
classification are not supported by this kernel.

Synthetic benchmark
-------------------

The repository's experiment, run with
``python experiments/domain_shift.py``, trains on two source domains
and evaluates an unseen third domain over 20 random seeds.

.. list-table::
   :header-rows: 1

   * - Model
     - Accuracy (mean ± SD)
     - ROC-AUC (mean ± SD)
   * - RBF
     - 0.7545 ± 0.0333
     - 0.9060 ± 0.0270
   * - Adaptive composite
     - 0.7275 ± 0.0299
     - 0.8652 ± 0.0333
   * - Domain-adaptive composite
     - 0.7307 ± 0.0309
     - 0.8702 ± 0.0338

The domain penalty modestly improved the adaptive composite in this
setting, but RBF performed best. This heuristic does not guarantee domain
invariance or improved generalization. Statistical significance and
real-world effectiveness have not been established.


Feature-group domain adaptation
-------------------------------

Version 0.0.1a5 allows each built-in component to use a different feature
subset. This lets the weighting heuristic downweight groups that exhibit
large source-domain discrepancies rather than only choosing among kernels
that all see the same features.

.. code-block:: python

   kernel = DomainAdaptiveCompositeKernel(
       kernels=[
           ("rbf", {"features": [0, 1], "gamma": 0.5}),
           ("rbf", {"features": [2], "gamma": 1.0}),
           ("rbf", {"features": [3, 4], "gamma": 0.5}),
       ],
       penalty=10.0,
   )
   # X_train must contain the five columns in the specified order.
   clf = SVDClassifier(kernel=kernel)
   clf.fit(X_train, y_train, domains=domains_train)

Feature-group benchmark
-----------------------

Run ``python experiments/feature_group_shift.py`` from the repository root.
The experiment uses predefined signal, nuisance, and noise feature groups,
two source domains, and an unseen third domain across 20 paired seeds.

.. list-table::
   :header-rows: 1

   * - Model
     - Accuracy (mean ± SD)
     - ROC-AUC (mean ± SD)
   * - Full-feature RBF
     - 0.7545 ± 0.0333
     - 0.9060 ± 0.0270
   * - Uniform feature groups
     - 0.8310 ± 0.0331
     - 0.9184 ± 0.0322
   * - Alignment-weighted feature groups
     - 0.8347 ± 0.0324
     - 0.9206 ± 0.0327
   * - Domain-adaptive groups (penalty 10)
     - 0.8637 ± 0.0275
     - 0.9415 ± 0.0181
   * - Oracle signal-only kernel
     - 0.8648 ± 0.0251
     - 0.9369 ± 0.0190

At penalty 10, the paired mean improvement over alignment-weighted groups
was 0.0290 in accuracy (pointwise 95% t interval 0.0185 to 0.0395)
and 0.0209 in ROC-AUC (0.0121 to 0.0298). Mean nuisance-group weight
fell from 0.3532 to 0.0529.

These results are exploratory. Feature groups were defined using knowledge
of the synthetic generator, and the penalty sweep was evaluated on the
same held-out domain scenarios. The intervals are not adjusted for
multiple comparisons. Neither an optimal penalty nor real-world
generalizability has been established. Select penalties using source-only
validation before evaluating independent target domains.
