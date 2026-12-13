from typing import get_args, get_type_hints

from talent_scout.state import GraphState, merge_dict


def test_merge_dict_overwrites_same_key():
    assert merge_dict({"0": "a", "1": "b"}, {"0": "c"}) == {"0": "c", "1": "b"}


def test_merge_dict_handles_none():
    assert merge_dict(None, {"0": "a"}) == {"0": "a"}


def test_batch_analyses_is_annotated_with_merge_dict():
    annotation = get_type_hints(GraphState, include_extras=True)["batch_analyses"]
    metadata = get_args(annotation)[1:]
    assert merge_dict in metadata


def test_state_is_total_false():
    assert GraphState.__total__ is False
    assert "postings" not in GraphState.__required_keys__
