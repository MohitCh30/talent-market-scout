from talent_scout.normalize import canonicalize_skills


def test_variants_merged():
    out = canonicalize_skills({"Postgres": 3, "PostgreSQL": 2, "SQL": 5})
    d = {s.skill: s.count for s in out}
    assert d["PostgreSQL"] == 5 and d["SQL"] == 5


def test_sorted_by_count_desc():
    out = canonicalize_skills({"Python": 1, "SQL": 9})
    assert [s.skill for s in out] == ["SQL", "Python"]
