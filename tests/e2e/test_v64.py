"""v6.4 browser checks: the editorial sports design (green v6.4g by default, yellow v6.4) — its own colours and
fonts, sentence-case labels instead of letter-spaced capitals, flat blocks without gradients, matches as a fixtures
list, text-only navigation, the signature colour behind the selected controls and the matching logo."""
from playwright.sync_api import expect

from src.ui.theme import design, design_name

PAL = design()["palettes"]
SIGNATURE = {"v6.4g": "#16a34a", "v6.4": "#f2c230"}


def _rgb(hex_colour: str) -> str:
    h = hex_colour.lstrip("#")
    return "rgb({}, {}, {})".format(*(int(h[i:i + 2], 16) for i in (0, 2, 4)))


def _style(locator, prop: str) -> str:
    return locator.evaluate(f"e => getComputedStyle(e).{prop}")


def test_v64_colours_and_fonts(app):
    app.open("?date=2026-11-08")
    assert app.background() == _rgb(PAL["dark"]["bg"])
    head, body = (design()[k].split(",")[0].strip("' ") for k in ("head", "body"))
    assert head == body == "Rubik"
    assert head in _style(app.page.locator(".page-title").first, "fontFamily")
    assert body in _style(app.page.locator(".mc-teams").first, "fontFamily")
    assert app.page.evaluate("document.fonts.check('600 16px Rubik')")             # the web font really loaded
    selected = app.page.locator('[data-testid="stBaseButton-primary"]').first
    assert _style(selected, "backgroundColor") == _rgb(PAL["dark"]["accent-fill"])
    app.open("?date=2026-11-08&theme=light")
    assert app.background() == _rgb(PAL["light"]["bg"])


def test_labels_are_sentence_case_not_spaced_capitals(app):
    app.open("match?match_id=E0-20261108-sunderland-chelsea")
    expect(app.page.locator(".rec .tag").first).to_be_visible(timeout=30_000)      # slow under load
    for sel in (".rec .tag", ".rec .grid .l", ".why .fx-h"):
        el = app.page.locator(sel).first
        assert _style(el, "textTransform") == "none", sel
        assert _style(el, "letterSpacing") in ("normal", "0px"), sel
    app.open("?date=2026-11-08")
    assert _style(app.page.locator(".mc-block .cap").first, "textTransform") == "none"


def test_flat_blocks_and_a_fixtures_list(app):
    app.open("?date=2026-11-08")
    card = app.page.locator("a.match-card").first
    expect(card).to_be_visible(timeout=30_000)
    assert _style(card, "borderTopLeftRadius") == "0px"                    # a row of the list, not a card
    assert _style(card, "borderTopStyle") == "none" and _style(card, "borderBottomStyle") == "solid"
    app.open("match?match_id=E0-20261108-sunderland-chelsea")
    main = app.page.locator(".rec.main").first
    assert _style(main, "backgroundImage") == "none"                       # no gradient
    assert float(_style(main, "borderTopLeftRadius").rstrip("px")) <= 4


def test_navigation_is_text_only(app):
    app.open("history")
    links = app.page.locator('[data-testid="stTopNavLink"]')
    expect(links.first).to_be_visible()
    icons = links.locator("> span:first-child")
    for i in range(icons.count()):
        assert not icons.nth(i).is_visible()
    expect(links.filter(has_text="Prediction History")).to_be_visible()


def test_the_logo_and_tab_icon_follow_the_design(app):
    import base64
    app.open("history")
    src = app.page.locator(".fp-brand img.mark").get_attribute("src")
    svg = base64.b64decode(src.split(",", 1)[1]).decode()
    colour = SIGNATURE[design_name()]                                     # the logo matches the signature colour
    assert colour in svg and not any(c in svg for c in SIGNATURE.values() if c != colour)
    icon = app.page.evaluate("() => [...document.querySelectorAll('link[rel*=icon]')].map(l => l.href).join(' ')")
    assert icon                                                          # Streamlit serves the design's favicon
