from talent_scout.schemas import Confidence
from talent_scout.score import confidence_for


def test_boundaries():
    assert confidence_for(7) is Confidence.LOW
    assert confidence_for(8) is Confidence.MEDIUM
    assert confidence_for(20) is Confidence.HIGH
