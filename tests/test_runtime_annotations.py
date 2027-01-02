"""Check the annotations that runtime API inspection resolves."""

from typing import get_type_hints

import numpy as np

from stagecoachml.classification import StagecoachClassifier


def test_predict_proba_annotations_resolve():
    """Expose prediction types to runtime tools."""
    assert get_type_hints(StagecoachClassifier.predict_proba)["return"] is np.ndarray
