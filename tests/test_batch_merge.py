from talent_scout.nodes.analyze import analyze_batch_node, fan_out, merge_node
from talent_scout.schemas import Analysis, BatchAnalysis, JobPosting, SkillCount


def _postings(n):
    return [
        JobPosting(
            id=str(i),
            title="Data Analyst",
            company="Acme",
            location="Bangalore",
            description="d",
            salary_min=1_000_000,
            salary_max=1_200_000,
            salary_currency="INR",
            salary_period="year",
        )
        for i in range(n)
    ]


def test_fan_out_chunks_by_batch_size():
    sends = fan_out({"postings": _postings(90)})
    assert len(sends) == 3  # BATCH_SIZE 40 -> 40 + 40 + 10


def test_merge_sums_and_dedupes_skills():
    state = {
        "postings": _postings(90),
        "batch_analyses": {
            "0": Analysis(skills=[SkillCount(skill="SQL", count=10)]),
            "1": Analysis(skills=[SkillCount(skill="SQL", count=5), SkillCount(skill="Python", count=3)]),
        },
    }
    out = merge_node(state)["analysis"]
    assert out.demand.posting_count == 90
    skills = {s.skill: s.count for s in out.skills}
    assert skills["SQL"] == 15 and skills["Python"] == 3


def test_merge_is_idempotent_on_reentry():
    state = {
        "postings": _postings(90),
        "batch_analyses": {"0": Analysis(skills=[SkillCount(skill="SQL", count=10)])},
    }
    first = merge_node(state)["analysis"]
    second = merge_node(state)["analysis"]
    assert first.model_dump() == second.model_dump()


def test_merge_ignores_stale_batch_keys():
    state = {
        "postings": _postings(40),  # exactly one batch
        "batch_analyses": {
            "0": Analysis(skills=[SkillCount(skill="SQL", count=5)]),
            "1": Analysis(skills=[SkillCount(skill="SQL", count=99)]),  # stale
        },
    }
    skills = {s.skill: s.count for s in merge_node(state)["analysis"].skills}
    assert skills["SQL"] == 5


def test_failed_batch_records_assumption(fake_llm):
    fake_llm.structured_responses[BatchAnalysis] = [ValueError("bad"), ValueError("bad")]
    result = analyze_batch_node({"batch_index": 0, "batch": _postings(2)}, fake_llm)
    assert result["assumptions"]


def test_skill_counts_are_capped_at_postings():
    state = {
        "postings": _postings(40),
        "batch_analyses": {"0": BatchAnalysis(skills=[SkillCount(skill="SQL", count=300)])},
    }
    skills = {s.skill: s.count for s in merge_node(state)["analysis"].skills}
    assert skills["SQL"] == 40
