
API reference
=============

CompositeKernel
---------------

Built-in kernel specifications may include a ``features`` parameter with
zero-based column indices, as described in :doc:`getting_started`.

.. autoclass:: svdynamics.CompositeKernel
   :members:
   :undoc-members:
   :show-inheritance:


AdaptiveCompositeKernel
-----------------------

.. autoclass:: svdynamics.AdaptiveCompositeKernel
   :members:
   :undoc-members:
   :show-inheritance:


DomainAdaptiveCompositeKernel
-----------------------------

.. autoclass:: svdynamics.DomainAdaptiveCompositeKernel
   :members:
   :undoc-members:
   :show-inheritance:


Domain weighting utilities
--------------------------

.. autofunction:: svdynamics.domain.kernel_domain_discrepancy

.. autofunction:: svdynamics.domain.domain_adaptive_weights


SVDClassifier
-------------

.. autoclass:: svdynamics.SVDClassifier
   :members:
   :undoc-members:
   :show-inheritance:


SVDRegressor
------------

.. autoclass:: svdynamics.SVDRegressor
   :members:
   :undoc-members:
   :show-inheritance:
