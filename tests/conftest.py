"""Shared fixtures: the data is generated once, in memory."""

from types import SimpleNamespace

import pytest

from src.generate_data import generate


@pytest.fixture(scope="session")
def data():
    rooms, listings, labels, issues = generate()
    return SimpleNamespace(rooms=rooms, listings=listings, labels=labels, issues=issues)
