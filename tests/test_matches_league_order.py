"""Matches displays major leagues first, then the remaining leagues alphabetically."""
import pytest

from src.ui import i18n
from src.ui.labels import matches_league_sort_key


@pytest.fixture(autouse=True)
def _english_language(monkeypatch):
    monkeypatch.setattr(i18n, "current_language", lambda: "en")


def test_featured_leagues_are_always_first():
    codes = ["D1", "SC0", "SP1", "E1", "F1", "N1", "I1", "E0"]
    assert sorted(codes, key=matches_league_sort_key) == [
        "E0", "SP1", "I1", "D1", "F1", "E1", "N1", "SC0"
    ]


def test_remaining_leagues_are_alphabetical_by_display_name():
    codes = ["P1", "E1", "N1", "D2", "B1"]
    assert sorted(codes, key=matches_league_sort_key) == [
        "D2", "E1", "N1", "P1", "B1"
    ]


def test_ukrainian_names_are_also_sorted_alphabetically(monkeypatch):
    monkeypatch.setattr(i18n, "current_language", lambda: "uk")
    codes = ["F2", "N1", "E1", "D2"]
    assert sorted(codes, key=matches_league_sort_key) == [
        "D2", "N1", "F2", "E1"
    ]
