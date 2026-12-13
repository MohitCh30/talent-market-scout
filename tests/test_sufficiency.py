from talent_scout.config import MAX_RETRIES, MIN_POSTINGS
from talent_scout.nodes.sufficiency import sufficiency


def test_enough_postings():
    assert sufficiency({"postings": [1] * MIN_POSTINGS}) == "analyze"


def test_thin_first_attempt_broadens():
    assert sufficiency({"postings": [], "retries": 0}) == "broaden"


def test_thin_but_retries_used_up():
    assert sufficiency({"postings": [], "retries": MAX_RETRIES}) == "analyze"
