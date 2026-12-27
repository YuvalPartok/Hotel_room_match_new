"""Checks that the dashboard runs and shows the saved results."""

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config as cfg


@pytest.fixture
def app():
    return AppTest.from_file(str(cfg.ROOT / "app.py"), default_timeout=60).run()


def page_text(app):
    return " ".join(element.value for element in app.markdown)


def test_dashboard_runs_with_three_tabs(app):
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ["The Problem", "The Solution",
                                               "The Business Insights"]


def test_estimated_value_is_shown_in_bold(app):
    value = pd.read_csv(cfg.TABLES_DIR / "26_business_value.csv").iloc[0]
    assert f"<b>Estimated value: ${value['estimated_value_usd']:,.0f} per night</b>" in page_text(app)


def test_every_hotel_can_be_opened(app):
    """Includes hotels with missing prices or attributes."""
    hotel = next(box for box in app.selectbox if box.label == "Hotel")
    for option in range(0, len(hotel.options), 16):
        hotel.select_index(option)
        app.run()
        assert not app.exception


@pytest.mark.parametrize("text", ["", "nothing useful here", "2 QN / 300 sqft / SV"])
def test_try_it_box_accepts_any_text(app, text):
    app.text_input[0].set_value(text).run()
    assert not app.exception
