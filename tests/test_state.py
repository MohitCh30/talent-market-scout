from typing import get_args, get_type_hints

from talent_scout.schemas import JobPosting
from talent_scout.state import GraphState, merge_dict, merge_postings


def _p(i, url="u"):
    return JobPosting(id=i, title="t", company="c", location="l", description="d", url=url)


def test_merge_dict_overwrites_same_key():
    assert merge_dict({"0": "a", "1": "b"}, {"0": "c"}) == {"0": "c", "1": "b"}


def test_merge_dict_handles_none():
    assert merge_dict(None, {"0": "a"}) == {"0": "a"}


def test_merge_postings_unions_and_dedupes():
    merged = merge_postings([_p("1", "a"), _p("2", "b")], [_p("2", "b"), _p("3", "c")])
    assert [p.id for p in merged] == ["1", "2", "3"]


def test_merge_postings_handles_none():
    assert [p.id for p in merge_postings(None, [_p("1")])] == ["1"]


def test_annotations_use_their_reducers():
    hints = get_type_hints(GraphState, include_extras=True)
    assert merge_dict in get_args(hints["batch_analyses"])[1:]
    assert merge_postings in get_args(hints["postings"])[1:]


def test_state_is_total_false():
    assert GraphState.__total__ is False
    assert "postings" not in GraphState.__required_keys__
