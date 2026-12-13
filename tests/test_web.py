import pytest

pytest.importorskip("streamlit")

from pathlib import Path  # noqa: E402

from streamlit.testing.v1 import AppTest  # noqa: E402

WEB = Path(__file__).resolve().parents[1] / "src" / "talent_scout" / "web.py"


def test_web_ui_renders():
    at = AppTest.from_file(str(WEB), default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Talent Market Scout"
    assert [i.label for i in at.text_input] == ["Role", "Location"]
