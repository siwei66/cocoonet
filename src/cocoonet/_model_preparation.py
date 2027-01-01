"""Validation of model candidates before fixed input preparation."""

from cocoonet._contracts.execution import ModelFamily


def validate_model_candidate(candidate: object, family: ModelFamily, /) -> None:
    """Check a live model's construction family and required operations.

    Parameters
    ----------
    candidate
        Live model instance supplied by the caller or reconstructed inside
        the isolated execution boundary.
    family
        Construction family selected at registration.

    Raises
    ------
    TypeError
        If the candidate is a class, fails the standard scikit-learn
        membership check, or lacks a callable fit or predict method.
    ValueError
        If the selected family is outside Phase 6.

    Notes
    -----
    The caller retains ownership of the candidate. This check neither fits
    the model nor calls its prediction methods. Probability prediction is
    optional, and fitted class labels are inspected during prediction.

    Node usage scope: Shared - Checks live candidates on the root or inside isolated execution.
    """
    if family is not ModelFamily.SKLEARN and family is not ModelFamily.SKLEARN_LIKE:
        raise ValueError(f"Unsupported Phase 6 model family: {family!r}.")

    if isinstance(candidate, type):
        raise TypeError("A model candidate must be an instance.")

    # Custom subclasses can inherit BaseEstimator while supplying their own implementation.
    if family is ModelFamily.SKLEARN:
        from sklearn.base import BaseEstimator

        if not isinstance(candidate, BaseEstimator) or not type(candidate).__module__.startswith("sklearn."):
            raise TypeError("The sklearn family requires a standard scikit-learn estimator.")

    for method in ("fit", "predict"):
        if not callable(getattr(candidate, method, None)):
            raise TypeError(f"A model candidate must provide callable {method}().")
