"""Smoke test: every dashboard page renders without an exception."""

from pathlib import Path

import pytest

st_testing = pytest.importorskip("streamlit.testing.v1")


@pytest.mark.parametrize(
    "page",
    ["Home", "Data Explorer", "Visualizations", "Risk Zones", "Classification", "Neural Network", "About"],
)
def test_page_renders(page):
    at = st_testing.AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180
    )
    at.run()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, at.exception
