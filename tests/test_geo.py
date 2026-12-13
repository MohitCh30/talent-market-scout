from talent_scout.geo import ADZUNA_COUNTRIES, infer_country


def test_infers_country_from_city_and_region():
    assert infer_country("Austin, Texas") == "us"
    assert infer_country("London") == "gb"
    assert infer_country("Bangalore") == "in"


def test_unknown_location_returns_none():
    assert infer_country("Atlantis") is None
    assert infer_country("") is None


def test_substring_is_not_a_match():
    # "india" must not match inside "indianapolis".
    assert infer_country("Indianapolis") == "us"


def test_all_mapped_codes_are_supported():
    for loc in ["Bangalore", "London", "Toronto", "Berlin"]:
        assert infer_country(loc) in ADZUNA_COUNTRIES
