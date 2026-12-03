"""Central configuration of the prediction system.

Everything that may need tuning (paths, seasons, model settings, market
lines, recommendation thresholds) lives here so the rest of the code never
hard-codes these values.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "local_data"

RESULTS_DIR = DATA_DIR / "results"          # raw Football-Data season files
FIXTURES_DIR = DATA_DIR / "fixtures"        # raw Football-Data fixtures file
PROCESSED_DIR = DATA_DIR / "processed"      # cleaned matches + features
MODELS_DIR = DATA_DIR / "models"            # trained models + metadata.json
PREDICTIONS_DIR = DATA_DIR / "predictions"  # prediction snapshots, picks, SHAP
API_DIR = DATA_DIR / "api"                  # cached raw API responses + quota log
ODDS_DIR = DATA_DIR / "odds"                # real bookmaker odds from the API providers
LIVE_DIR = DATA_DIR / "results_live"        # fresh fixtures / results from the API providers

# ---------------------------------------------------------------------------
# Data source
# ---------------------------------------------------------------------------
FOOTBALL_DATA_URL = "https://www.football-data.co.uk"
FOOTBALL_DATA_RESULTS_PATH = "mmz4281"      # /mmz4281/2526/E0.csv
FOOTBALL_DATA_FIXTURES_FILE = "fixtures.csv"
HTTP_TIMEOUT = 30
# Look of the website: "v6.4g" (default, green); "v6.4" (yellow), "v6.3", "v6.2", "v6.1" and "v6" are kept
# for a rollback. Can also be set
# with the environment variable / Streamlit secret FP_DESIGN; scripts/use_design.py switches both this and
# the widget colours in .streamlit/config.toml.
UI_DESIGN = "v6.4g"

# ---------------------------------------------------------------------------
# API providers (keys come from the environment or a local, uncommitted .env)
# ---------------------------------------------------------------------------
def _load_dotenv(path: Path = ROOT_DIR / ".env") -> None:
    import os
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def api_key(name: str) -> str | None:
    import os
    _load_dotenv()
    return os.environ.get(name) or None


API_FOOTBALL_URL = "https://v3.football.api-sports.io"
API_FOOTBALL_BOOKMAKER = 8          # Bet365 — same bookmaker as the Football-Data prices
API_FOOTBALL_DAILY_LIMIT = 100      # free plan
# The free API-Football plan only serves fixtures from yesterday to tomorrow and
# odds of seasons 2022-2024, so current-season odds come from The Odds API.
API_FOOTBALL_ODDS = False
API_FIXTURE_DAYS_BACK = 1           # fresh results of yesterday and today
API_FIXTURE_DAYS_AHEAD = 1          # fixtures of tomorrow
API_FOOTBALL_PLAN_DAYS_BACK = 1     # the free plan serves dates from yesterday only (checked 04.11.2026)

ODDS_API_URL = "https://api.the-odds-api.com/v4"
# Bookmaker priority (UK region). Exchanges are skipped: their prices are
# before commission and not comparable with fixed-odds bookmakers.
ODDS_API_BOOKMAKERS = ("williamhill", "paddypower", "skybet", "coral", "ladbrokes_uk", "betfred_uk",
                       "unibet_uk", "betfair_sb_uk", "virginbet", "leovegas", "livescorebet", "betvictor")
ODDS_API_EXCLUDED_BOOKMAKERS = ("betfair_ex_uk", "matchbook", "smarkets")
# Free plan: 500 credits / month (verified 2026-10-12). Costs:
#   /events                     0 credits (fixtures of the coming week)
#   /odds (whole league)        1 credit per featured market (h2h, totals)
#   /events/{id}/odds (1 match) 1 credit per additional market returned
ODDS_API_MARKETS = ("h2h", "totals")
ODDS_API_EXTENDED_MARKETS = ("btts", "double_chance", "alternate_totals", "alternate_totals_corners")
ODDS_API_WINDOW_HOURS = 96          # price matches starting within the next 4 days
ODDS_API_REFRESH_HOURS = 20         # never ask the same league / match again sooner
ODDS_API_RUN_BUDGET = 60            # credits one pipeline run may spend
ODDS_API_MONTHLY_RESERVE = 30       # stop when fewer credits than this are left
# Additional markets are bought per match: top divisions first, then by kick-off.
ODDS_API_EXTENDED_TIERS = (1,)
# The Odds API is the fallback once OddsPapi is configured (no double spending on the same prices).
ODDS_API_ENABLED = True
# ODDS_API_FALLBACK (environment or GitHub variable): "off" (default) — never call The Odds API (its prices
# already stored are still read); "missing" — only matches / markets that no other provider priced;
# "always" — v4 behaviour. The free credits are kept for a decision made by hand.
ODDS_API_FALLBACK_DEFAULT = "off"


def odds_api_fallback() -> str:
    import os
    _load_dotenv()
    value = (os.environ.get("ODDS_API_FALLBACK") or ODDS_API_FALLBACK_DEFAULT).strip().lower()
    return value if value in ("missing", "off", "always") else ODDS_API_FALLBACK_DEFAULT

def odds_api_leagues() -> set[str]:
    """Leagues for which The Odds API may be used although the fallback is off (repository variable
    ODDS_API_LEAGUES, e.g. "T1"): only where OddsPapi has no league at all. Empty by default, so no credit
    is spent unless the owner sets it. Cost (checked 04.11.2026): 1X2 + totals of a whole league = 2 credits
    per request; BTTS / double chance / other lines are bought per match (about 4-5 credits each)."""
    import os
    _load_dotenv()
    raw = os.environ.get("ODDS_API_LEAGUES") or ""
    return {c.strip().upper() for c in raw.replace(";", ",").split(",") if c.strip()}


# OddsPapi v4 (https://oddspapi.io/en/docs) — key ODDSPAPI_KEY in .env / GitHub Secrets.
# Free plan: 250 billable requests / month, pre-match odds of all bookmakers;
# /historical-odds and /account are free (historical archive since January 2026).
# Cooldowns between calls: odds 0.5 s, fixtures 2 s, historical-odds 5 s, others 1 s.
ODDSPAPI_URL = "https://api.oddspapi.io/v4"
ODDSPAPI_SPORT_ID = 10                    # soccer
ODDSPAPI_MONTHLY_RESERVE = 20             # billable requests never spent (manual checks, retries)
ODDSPAPI_RUN_BUDGET = 8                   # caps fixture discovery + grouped live odds requests per daily run
ODDSPAPI_MONTHLY_REQUEST_CAP = 230         # free 250-request plan, keep at least 20 in reserve
ODDSPAPI_WINDOW_DAYS = 4                  # price matches starting within the next 4 days
ODDSPAPI_REFRESH_HOURS = 12               # never ask the same match again sooner (empty answers too)
# On the free plan /historical-odds is restricted to FINISHED fixtures (403 for upcoming).
# Upcoming odds: use /odds-by-tournaments (one billable request per 5 leagues and bookmaker).
# "odds" remains available for single-fixture debugging; historical downloads of finished fixtures
# are handled separately by scripts/oddspapi_history.py.
ODDSPAPI_ODDS_SOURCE = "tournament"
# Bookmaker priority (max 3 per historical request); exchanges are never used.
ODDSPAPI_BOOKMAKERS = ("bet365", "pinnacle", "williamhill")
ODDSPAPI_EXCLUDED_BOOKMAKERS = ("betfair-ex", "matchbook", "smarkets", "4casters", "polymarket", "kalshi")
# Tournament ids (community-documented; the rest are resolved from /tournaments once and
# stored in local_data/api/oddspapi/tournaments.json).
ODDSPAPI_TOURNAMENTS = {"E0": 17, "E1": 18, "SP1": 8, "SC0": 36, "N1": 37, "B1": 38, "P1": 238, "I1": 23,
                        "D1": 35, "F1": 34}

# ---------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------
# A season is identified by its starting year (2025 -> season 2025/26,
# code "2526" in Football-Data URLs).
FIRST_SEASON = 2021


def current_season(today: date | None = None) -> int:
    """Season that is in progress on ``today`` (new seasons start in July)."""
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def season_code(season: int) -> str:
    return f"{season % 100:02d}{(season + 1) % 100:02d}"


def season_label(season: int) -> str:
    return f"{season}/{(season + 1) % 100:02d}"


def season_of(day, calendar: str = "european") -> int:
    """Season a match date belongs to.

    "european": seasons run July-June and are named by the starting year;
    "calendar_year": the season is the calendar year (e.g. Brazil, MLS).
    """
    if calendar == "calendar_year":
        return day.year
    return day.year if day.month >= 7 else day.year - 1


# Temporal evaluation scheme (relative to the current season):
#   TRAIN       all completed seasons before VALIDATION
#   VALIDATION  current - 2   -> used by Hyperopt only
#   TEST        current - 1   -> untouched until the final evaluation
#   CURRENT     current       -> live out-of-sample predictions
VALIDATION_OFFSET = 2
TEST_OFFSET = 1

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
FORM_WINDOWS = (5, 10, 15)
H2H_WINDOW = 5
LEAGUE_PRIOR_WINDOW = 300     # matches used for running league averages
REST_DAYS_CAP = 30            # long breaks (season start) are capped
# Odds are NOT model inputs. Flip to True to append market-implied
# probabilities to every model's feature set (see features/sets.py).
USE_ODDS_FEATURES = False

# ---------------------------------------------------------------------------
# Modelling
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
HYPEROPT_EVALS = {
    "result": 30,
    "home_goals": 20,
    "away_goals": 20,
    "corners": 20,
}
EARLY_STOPPING_ROUNDS = 50
MAX_ESTIMATORS = 1500
# A league needs this share of matches with corner statistics before the
# corners market is offered for it.
MIN_STAT_COVERAGE = 0.8
MAX_GOALS = 10                 # score matrix is (MAX_GOALS + 1) x (MAX_GOALS + 1)

# ---------------------------------------------------------------------------
# Markets
# ---------------------------------------------------------------------------
TOTAL_GOAL_LINES = (1.5, 2.5, 3.5)
CORNER_LINES = (8.5, 9.5, 10.5)
DEFAULT_CORNER_LINE = 9.5
# Handicap lines from the home team's perspective. Whole lines are 3-way
# European handicaps (home / draw / away after the handicap); half lines are
# 2-way handicaps (a draw after the handicap is impossible).
HANDICAP_LINES = (-2.5, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 2.5)
EXACT_SCORE_TOP_N = 5

# Markets whose single most likely selection is stored in the prediction
# history for every match (role = "market").
HISTORY_MARKETS = ("1X2", "TOTAL_2.5", "BTTS", "DOUBLE_CHANCE", "CORNERS_9.5", "EXACT_SCORE")

# ---------------------------------------------------------------------------
# Recommendation layer (main / risk prediction) — see markets/recommendation.py
# ---------------------------------------------------------------------------
# Draw-aware 1X2 decision rule argmax(P(H), m*P(D), P(A)) and the Dixon-Coles
# correction of the score matrix; both decided on the validation season
# (scripts/decision_study.py): the draw rule lowered accuracy (49.7 % -> 47.6 %)
# and changed the return at real odds only within noise; Dixon-Coles' rho was
# unstable between the two halves of the season with no gain, so both are off.
DRAW_RULE = False
# Keep off. v6.2 (experiments/v6_2/goal_distributions): rho is fitted on the raw goal rates but applied before
# the reconciliation with the 1X2 classifier; that rho (−0.01 … −0.06) makes exact-score log loss worse, while the
# rho that fits after reconciliation is ≈ 0. If ever switched on, fit rho on reconcile_with_1x2(score_matrix(...)).
DIXON_COLES = False
# v6 (experiments/v6_research, walk-forward 2023/24 + 2024/25, 2025/26 reported only): the probabilities stay
# as they are (they were already well calibrated — mean P(draw) 0.25–0.26 vs 26 % draws; class weights,
# temperature / vector scaling, a binary draw model and Dixon–Coles did not improve log loss on both folds).
# Only the NAMED outcome changes: a draw when P(D) >= 0.28 and |P(H) - P(A)| <= 0.20. Macro F1 0.37 -> 0.44,
# draw recall 0.2 % -> 25–35 %, accuracy 49.7 % -> 46–48 %. Main / Risk, EV and all markets use the
# probabilities and are not affected.
DRAW_THRESHOLD = 0.28
DRAW_MAX_GAP = 0.20

# Main / Risk ranking (src/markets/recommendation.py). The weights were chosen
# on the validation season 2024/25 by scripts/decision_study.py (36 Main and
# 72 Risk variants, real Bet365 prices): Main ROI -3.6 % (v4 rule -3.7 %); Risk
# (never the same bet as Main nor a bet against it) average odds 3.5, hit rate 28 %,
# real price for 92 %, ROI -5.9 %.
MAIN_MIN_PROBABILITY = 0.40
MAIN_MAX_PROBABILITY = 0.85
MAIN_PREFERRED_ODDS = (1.40, 2.50)       # soft preference, not a hard range
MAIN_ODDS_SOFTNESS = 0.15                # width of the decay outside it (log-odds)
MAIN_EV_WEIGHT = 0.5                     # bonus / penalty for EV at a real price (EV clipped to ±0.3)
MAIN_UNPRICED_FACTOR = 0.8               # a selection without a real price must be clearly better
MAIN_PROBABILITY_POWER = 1.0
MAIN_VALUE_FIRST_MIN_EV = None          # e.g. 0.03: prefer real prices with EV >= 3 % when available
RISK_MIN_PROBABILITY = 0.12              # keeps Risk a model result, not a lottery ticket
RISK_PREFERRED_ODDS = (3.00, 6.00)       # soft; validation: average Risk odds 3.5
RISK_ODDS_SOFTNESS = 0.20
RISK_EV_WEIGHT = 0.0                     # no EV requirement or bonus for Risk
RISK_UNPRICED_FACTOR = 0.8
RISK_PROBABILITY_POWER = 0.5             # less pull towards the most likely of the long shots

# How much each market's model output is trusted when ranking candidates.
MARKET_RELIABILITY = {
    "1X2": 1.00,
    "TOTAL": 1.00,
    "BTTS": 0.95,
    "DOUBLE_CHANCE": 0.90,
    "HANDICAP": 0.90,
    "EHANDICAP": 0.85,
    "CORNERS": 0.85,
    "EXACT_SCORE": 0.50,
}

# Predictions are settled as VOID when no result appears this long after
# the scheduled date (postponed / abandoned match).
VOID_AFTER_DAYS = 21
