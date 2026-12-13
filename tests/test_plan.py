from talent_scout.nodes.plan import plan_node
from talent_scout.schemas import HiringRequest


def _state(country_answer=None):
    state = {"request": HiringRequest(role="Data Analyst", location="Bangalore")}
    if country_answer is not None:
        state["answers"] = {"country": country_answer}
    return state


def test_country_answer_normalized_to_code():
    assert plan_node(_state("India"))["search_plan"].country == "in"


def test_vague_country_answer_falls_back():
    assert plan_node(_state("idk"))["search_plan"].country == "in"


def test_country_inferred_from_location():
    state = {"request": HiringRequest(role="Data Analyst", location="London")}
    assert plan_node(state)["search_plan"].country == "gb"
