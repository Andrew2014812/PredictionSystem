"""v6.4 designs: every design's logo and favicon exist, colours keep WCAG contrast, the green variant uses the
logo's green with dark text on it."""
from pathlib import Path

import pytest

from src.ui import theme as T

ASSETS = Path(__file__).resolve().parents[1] / "assets"


@pytest.mark.parametrize("name", list(T.DESIGNS))
def test_every_design_has_its_logo_and_favicon(name):
    d = T.DESIGNS[name]
    for theme in ("dark", "light"):
        assert (ASSETS / f"{d.get('logo', T.LOGO)}-{theme}.svg").exists()
    assert (ASSETS / d.get("favicon", T.FAVICON)).exists()


@pytest.mark.parametrize("name", ["v6.4", "v6.4g"])
@pytest.mark.parametrize("theme", ["dark", "light"])
def test_v64_text_colours_are_readable(name, theme):
    p = T.DESIGNS[name]["palettes"][theme]
    for text in ("text", "muted", "faint", "accent", "pos", "neg", "risk"):
        for surface in ("bg", "surface", "surface-2"):
            assert T.contrast(p[text], p[surface]) >= 4.5, (name, theme, text, surface)
    assert T.contrast(p["on-accent"], p["accent-fill"]) >= 4.5            # text on the selected controls


def test_the_green_variant_uses_the_logo_green():
    assert T.PALETTES_V64G["dark"]["accent-fill"] == T.PALETTES_V64G["light"]["accent-fill"] == "#16a34a"
    assert "#16a34a" in (ASSETS / "footpredict-mark-dark.svg").read_text()
    assert "#f2c230" in (ASSETS / "footpredict-mark-v64-dark.svg").read_text()


def test_designs_from_v63_on_have_the_new_team_header():
    assert [n for n, d in T.DESIGNS.items() if d.get("team_header")] == ["v6.3", "v6.4", "v6.4g"]
    assert T.DEFAULT_DESIGN == "v6.4g"
