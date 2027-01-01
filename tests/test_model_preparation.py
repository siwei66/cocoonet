"""Tests for Phase 6 model candidate validation."""

import pytest
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cocoonet._contracts.execution import ModelFamily
from cocoonet._model_preparation import validate_model_candidate


def test_validate_model_candidate_accepts_standard_estimators_without_fitting() -> None:
    """Accept native estimators, ensembles, and pipelines in their initial state."""
    tree = DecisionTreeClassifier(max_depth=3, random_state=17)
    forest = RandomForestClassifier(n_estimators=2, random_state=19)
    pipeline = Pipeline([("scale", StandardScaler()), ("tree", tree)])

    for candidate in (tree, forest, pipeline):
        validate_model_candidate(candidate, ModelFamily.SKLEARN)

    assert not hasattr(tree, "tree_")
    assert not hasattr(forest, "estimators_")
    assert tree.max_depth == 3
    assert forest.random_state == 19


def test_validate_model_candidate_accepts_custom_model_without_probabilities() -> None:
    """Accept a live model before fitted labels or probability methods exist."""

    class FirstTarget:
        """Learn the first target and repeat it for each input row."""

        def fit(self, features: list[int], targets: list[str]) -> None:
            """Retain the first training target."""
            self.label = targets[0]

        def predict(self, features: list[int]) -> list[str]:
            """Repeat the retained target for each row."""
            return [self.label] * len(features)

    candidate = FirstTarget()

    validate_model_candidate(candidate, ModelFamily.SKLEARN_LIKE)
    assert not hasattr(candidate, "label")


def test_validate_model_candidate_routes_custom_subclasses_to_sklearn_like() -> None:
    """Distinguish a user-defined subclass from a native estimator."""

    class CustomTree(DecisionTreeClassifier):
        """Specialize a decision tree under a user-defined class."""

    candidate = CustomTree()

    with pytest.raises(TypeError, match="standard scikit-learn estimator"):
        validate_model_candidate(candidate, ModelFamily.SKLEARN)

    validate_model_candidate(candidate, ModelFamily.SKLEARN_LIKE)


def test_validate_model_candidate_rejects_transformer_without_predict() -> None:
    """Require prediction even when the candidate belongs to scikit-learn."""
    with pytest.raises(TypeError, match=r"callable predict\(\)"):
        validate_model_candidate(StandardScaler(), ModelFamily.SKLEARN)


def test_validate_model_candidate_rejects_noncallable_fit() -> None:
    """Reject an attribute that cannot perform fitting."""

    class InvalidModel:
        """Expose a noncallable fit attribute and a prediction method."""

        fit = None

        def predict(self, features: list[int]) -> list[int]:
            """Return the input values."""
            return features

    with pytest.raises(TypeError, match=r"callable fit\(\)"):
        validate_model_candidate(InvalidModel(), ModelFamily.SKLEARN_LIKE)


def test_validate_model_candidate_rejects_class_definitions() -> None:
    """Reject unbound estimator methods on a class definition."""
    with pytest.raises(TypeError, match="must be an instance"):
        validate_model_candidate(DecisionTreeClassifier, ModelFamily.SKLEARN_LIKE)


def test_validate_model_candidate_rejects_base_estimator_without_fit() -> None:
    """Require a usable training operation on a native estimator."""
    with pytest.raises(TypeError, match=r"callable fit\(\)"):
        validate_model_candidate(BaseEstimator(), ModelFamily.SKLEARN)


@pytest.mark.parametrize("family", [ModelFamily.PYTORCH, ModelFamily.COCOONET])
def test_validate_model_candidate_rejects_unsupported_families(family: ModelFamily) -> None:
    """Reject families outside the Phase 6 adapters."""
    with pytest.raises(ValueError, match="Unsupported Phase 6 model family"):
        validate_model_candidate(DecisionTreeClassifier(), family)
