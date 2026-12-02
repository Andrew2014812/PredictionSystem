# FootPredict

Football prediction website built on machine learning. Diploma project:
*«Інформаційна система прогнозування результатів спортивних подій на основі машинного навчання»*.

FootPredict:

* turns historical Football-Data results into leak-free pre-match features;
* trains four specialised **XGBoost** models (match result, home goals, away goals, total corners) with Elo and
  opponent-adjusted features;
* derives consistent probabilities for 1X2, double chance, totals, BTTS, exact score, handicap and corners;
* attaches **real bookmaker odds only** (never derived or simulated prices) and computes expected value;
* picks a **Main prediction** and a **Risk prediction** for every match it can predict;
* explains every prediction with **SHAP** in plain language;
* records predictions **before kick-off only** (every pre-match version is archived, the last one before
  kick-off counts), settles them — Asian handicaps with refunds — and reports profit / ROI;
* runs as a multi-page Streamlit website in English with dark / light theme, a header team search and times in
  the visitor's own time zone.

Live: <https://football-prediction-diploma.streamlit.app>

---

## Architecture

```
Football-Data CSV (history, Bet365 prices)      API-Football / The Odds API (fresh fixtures, results, odds)
        │  src/data/                                   │  src/providers/  (cached, quota-aware)
        └──────────────► unified match table ◄─────────┘   team-name aliases, no fuzzy matching
                               │
                 leak-free pre-match features            src/features/
                               │
            4 × XGBoost  (Hyperopt on the validation season)     src/modelling/
          P(H/D/A), λ_home, λ_away, μ_corners
                               │
     score matrix (Poisson, aligned with 1X2) → markets           src/markets/
                               │
          real odds → EV → Main / Risk prediction                 src/markets/odds.py, recommendation.py
                               │
     prediction store → settlement → Main profit / ROI            src/prediction/, src/analytics/
                               │
             SHAP explanation (on demand, per model version)      src/explain/
                               │
                     Streamlit UI (English, dark / light)         app.py, views/, src/ui/
```

| Path | Content |
|---|---|
| `app.py` | entry point: brand, navigation, team search and theme switch |
| `views/` | pages: matches, match details, history, leagues, teams, analytics, model analysis |
| `scripts/` | `run_pipeline.py` (update, modes results / odds / full), `retrain_models.py`, `decision_study.py`, `odds_credits.py`, `check_team_aliases.py`, `migrate_prediction_history.py`, `update_data.py`, `build_features.py`, `migrate_real_odds.py` |
| `src/config.py` | all settings (paths, seasons, API, markets, recommendation thresholds) |
| `src/leagues.py` | league registry with provider ids, season calendar and full-support flag |
| `src/data/` | Football-Data download, normalisation, match identity, deduplication |
| `src/providers/` | API-Football, The Odds API, Football-Data prices, aliases, cache, credit ledger, collection |
| `src/features/` | feature builder, Elo ratings, feature sets per model, feature dictionary, readable names |
| `src/modelling/` | tasks, preprocessing, Hyperopt training, draw decision rule, evaluation, registry |
| `src/markets/` | distributions, markets, real-odds layer, main / risk rules |
| `src/prediction/` | prediction engine, prediction store, settlement |
| `src/explain/` | football facts, SHAP and the plain-language explanation |
| `src/analytics/` | team / league statistics, profit and ROI |
| `src/ui/` | theme (CSS variables), translations, components, cached data access |
| `tests/` | unit tests; `tests/e2e/` Playwright browser tests |
| `local_data/` | results, fixtures, live results, odds, features, models, predictions |

## Data sources

Only **real bookmaker prices** are used. A selection without a published price shows no odds and no EV;
nothing is derived, estimated or simulated, and every price keeps its provider, bookmaker and time.

| Source | Used for | Free plan | Role |
|---|---|---|---|
| [Football-Data](https://www.football-data.co.uk) | history: results, shots, corners, cards; Bet365 1X2, total 2.5, Asian handicap (half and whole lines) | free download | model training, historical prices |
| [OddsPapi](https://oddspapi.io) v4 | fixtures and real odds of many bookmakers for 1X2, double chance, totals, BTTS, correct score, Asian / European handicap, corner totals; historical odds since January 2026 | 250 requests / month; historical odds free | **main odds provider** (see below) |
| [API-Football](https://www.api-football.com) v3 | fixtures and final scores (yesterday … tomorrow); club badge URLs | 100 requests / day; seasons 2022–2024 only for odds and team lists | fresh results |
| [The Odds API](https://the-odds-api.com) v4 | 1X2 / totals per league, BTTS, double chance, goal and corner lines per match (UK bookmakers) | 500 credits / month | fallback (`ODDS_API_ENABLED`) |

When several providers price a selection: OddsPapi → API-Football → The Odds API → Football-Data. The website
never calls an API: it only reads files written by the pipeline, so opening it costs no quota.

### OddsPapi: setup and quota

1. Create a free account at <https://oddspapi.io> and copy the API key.
2. Locally: add `ODDSPAPI_KEY=...` to `.env` (git-ignored). For the cloud update: GitHub → Settings → Secrets and
   variables → Actions → *New repository secret* `ODDSPAPI_KEY`. Never put the key in code, tests or commits.
3. `python scripts/odds_credits.py` shows the requests left (no API call).

Costs per odds update (`--mode odds`): the market catalogue and the tournament list are fetched once and cached
(months); **one** `/fixtures` request lists the fixtures of the next 4 days in all leagues; prices come from
`/historical-odds` (free, one call per match with a 5-second pause) or, if that endpoint does not serve upcoming
matches, from `/odds` (1 request per match within `ODDSPAPI_RUN_BUDGET`). Safeguards
(`local_data/api/oddspapi/ledger.json`, committed): a match is not asked again within 12 h — also when the
answer was "no odds" — but a temporary error (network, 5xx) may be retried; a monthly reserve of 20 requests is
never spent; the API's own counter (`/account`, free) is read every run.

Transport (`src/providers/oddspapi.py`): a minimum gap between any two requests plus each endpoint's own
cooldown; **429** answers are retried after the `Retry-After` time (or the wait named in the body) with a
growing back-off, at most 4 attempts; network errors and 5xx back off exponentially; a monthly-quota answer
stops the run at once (no further requests) and is reported. Successful answers are cached, so a re-run does
not ask again. Matches are priced in kick-off order and the prices are saved every 25 matches, so an
interrupted run keeps its work. Every stored price has match id, provider, bookmaker, market, line,
selection, odds, the bookmaker's quote time, the fetch time and the kick-off. A bookmaker whose lines
contradict each other (P(over) rising with the line, a handicap ladder in the wrong order — a swapped line)
is dropped for that market and counted in the run summary. `python scripts/oddspapi_inspect.py --fixture <id>
--market <name>` prints the raw quotes of one match for checking.

**The Odds API is off by default.** `ODDS_API_FALLBACK` (env / GitHub *variable*): `off` (default) never calls
it — its prices already stored are still used; `missing` buys a market only when no provider has priced it.

### Historical odds (2026)

OddsPapi keeps every price snapshot since January 2026. `scripts/oddspapi_history.py` first prints an
estimate only (dry run); `--go` downloads, per league, the fixtures (1 request per league, remembered so a
resumed run does not pay again) and then the snapshots of each played match (free endpoint, ≈600 matches an
hour), saving every 50 matches. Default range: the current season from 1 August (priority); January–May 2026 is
optional (`--since 2026-01-01 --until 2026-05-31`). A fixture is used only when it maps to a played match of our
data (league, UK date, both teams); the pre-match price is the last snapshot strictly before kick-off, never a
later one. `--report` prints the coverage per league and market group (no request) and saves it to
`local_data/api/oddspapi/history_coverage.json`. Training still uses Football-Data seasons
2021/22 onward; the 2026 prices are used to evaluate predictions. A historical prediction is only evaluated
with the model whose training data ended before that match (the evaluation model for 2025/26, the production
model for 2026/27 matches), never with a model that saw the result.

### Team and match matching

One internal team id — `"<country>|<Football-Data name>"` — and, per provider, the provider's team ids
(`local_data/teams/provider_ids.json`). A provider id is learned only from an unambiguous name match inside the
right league (`src/providers/aliases.py`: accents, prefixes, aliases, unique word-subset match) and never
re-assigned; an id that contradicts the name is refused and reported. Odds are attached to a match only when
league, date and both teams agree. Unmatched names: `local_data/api/unmatched_teams.csv`;
`python scripts/check_team_aliases.py` checks the cached responses.

### The Odds API credits (fallback)

Costs: `/events` 0 credits; `/sports/{league}/odds` 1 credit per market (h2h + totals = 2 per league);
`/events/{id}/odds` 1 credit per returned market (≈4 per match for BTTS, double chance, goal and corner lines).
The free 500 credits cover the 1X2 / totals of every league a few times a week plus extended markets for about
100 top-league matches a month — full coverage of all markets is not possible for free.

Safeguards (`src/providers/ledger.py`, committed as `local_data/api/the_odds_api/ledger.json` because the CI
cache does not persist): a league is not asked again within 20 h and a match's extended markets are bought once
— also when the answer was empty; every run has a credit budget (`--credit-budget`, default 60) and a monthly
reserve of 30 credits is never spent. `python scripts/odds_credits.py` prints the remaining credits and the
last requests without calling the API.

### Supported leagues — full support only

21 divisions: England 1–4, Scotland 1–4, Spain 1–2, Italy 1–2, Germany 1–2, France 1–2, Netherlands,
Belgium, Portugal, Turkey, Greece. Every enabled league has several seasons of results with shots, shots on
target, corners and cards (tested in `tests/test_rules.py`), so every model and market works.

Not included: the English National League (only ≈5 % of matches have corner statistics) and the 16 extra
Football-Data leagues (Argentina, Austria, Brazil, China, Denmark, Finland, Ireland, Japan, Mexico, Norway,
Poland, Romania, Russia, Sweden, Switzerland, USA), whose files contain goals and closing 1X2 odds only — no
shots, corners or cards. The registry already supports calendar-year seasons (`calendar="calendar_year"`)
should a complete source for such leagues become available.

UEFA competitions and full calendars (cups) were researched: there is no free, licence-clean source with the
statistics the models need (shots, corners), so they are not included.

## Features and leakage protection

Matches are processed **day by day**: the features of every match on day *D* come from matches before *D*;
only then are the results of *D* added. Future fixtures and API rows get features but never update tables,
form, ratings or targets. Groups: league table, season statistics, home / away, form 5 / 10 / 15, venue form,
event frequencies, trends, rest days, head-to-head, attack-vs-defence and strength gaps, corner pressure,
league context, **Elo ratings** (K = 20, home advantage 60, goal-difference multiplier, 80 % carried over
between seasons, tier-dependent start) and **opponent-adjusted form** (average opponent Elo, results against
the Elo expectation, goals / corners minus what those opponents usually allow). Missing values stay `NaN`.
Odds are **not** model inputs (`USE_ODDS_FEATURES = False`). Model Analysis has a searchable feature dictionary.

Ablation on the validation season (same tuned parameters, lower is better): result log loss 1.0148 → 1.0125
with Elo + opponent-adjusted form; home goals Poisson deviance 1.1132 → 1.1092 with Elo; away goals 1.1281 →
1.1242 with Elo + opponent-adjusted form; corners unchanged (1.1725 — the new features did not help).

## Models

| Model | Algorithm | Target | Objective | Hyperopt metric |
|---|---|---|---|---|
| Result | `XGBClassifier` | H / D / A | `multi:softprob` | log loss |
| Home goals | `XGBRegressor` | home goals | `count:poisson` | Poisson deviance |
| Away goals | `XGBRegressor` | away goals | `count:poisson` | Poisson deviance |
| Corners | `XGBRegressor` | total corners | `count:poisson` + negative-binomial dispersion | Poisson deviance |

Temporal evaluation (current season 2026/27): **train** 2021/22–2023/24, **validation** 2024/25 (Hyperopt,
early stopping and every design decision), **test** 2025/26, **current** season predicted out-of-sample. Two
model sets are saved: the evaluation model (train + validation, scored on test, fills the test-season history)
and the production model (all completed seasons).

The test season has been looked at during development (v2–v4), so it is no longer a strictly untouched test.
`scripts/decision_study.py` therefore also runs a **walk-forward** check (train on all earlier seasons, evaluate
the next): result-model log loss 1.006 (2023/24), 1.012 (2024/25), 1.015 (2025/26) against 1.07–1.08 for the
frequency baseline.

### Decision rules (validation season only)

`scripts/decision_study.py` fits the models on the train seasons, predicts 2024/25 (7,129 matches) and compares
the rules; results are saved in `local_data/models/decision_study.json` (not shown on the website):

* **Draw rule** `argmax(P(H), 1.4·P(D), P(A))` — draw recall 0.2 % → 26 %, but accuracy 49.7 % → 47.6 %; the
  1X2 return at real odds moves only within noise (−5.9 % vs −5.2 %, ≈1.2 pp standard error). **Removed**: the named outcome is the most
  probable one; draw probabilities are unchanged and used by every market.
* **Calibration** — expected calibration error ≈ 1 % for 1X2, over 2.5, BTTS and double chance; temperature
  scaling changes log loss by less than 0.0001. Not adopted (not needed).
* **Dixon-Coles** low-score correction — rho unstable between the two halves of the season (−0.06 / +0.007), no
  gain in exact-score log loss or totals / BTTS Brier. Implemented (`DIXON_COLES`), **off**.

### v5 study of the XGBoost models (validation 2024/25, `experiments/xgb_v5`)

Paired bootstrap over matches (95 % interval of the loss difference):

* **Elo**: removing Elo makes every model clearly worse — 1X2 log loss 1.0118 → 1.0152, home goals Poisson
  deviance 1.1087 → 1.1161, away goals 1.1240 → 1.1283 (intervals exclude 0). Elo stays inside the models but is
  never shown to users as an argument.
* **Draws**: P(draw) is well calibrated (mean 25.8 % vs 26.0 % actual) but almost never the largest of the three
  (maximum 0.36, median gap to the favourite 0.19), so an honest arg-max names a draw in ~0.1 % of matches. Draws
  are more frequent between close teams (30 % vs 20 %), yet draw-specific features and a separate binary draw
  model (best blend weight 0) did not improve the probabilities. Draws therefore appear as Risk predictions,
  not by inflating P(draw).
* **Feature selection** (top 30 / 60 / 100 by gain) and **per-league corner dispersion**: no improvement.
* **Calibration** of Asian handicap lines (ECE ≤ 1.6 %, refund rates as predicted) and corner lines (ECE 1.7–2.5 %).

### Corners

Total corners use a Poisson XGBoost model with negative-binomial dispersion estimated on validation residuals.
Compared on validation: corner-specific features, shot-pressure features, separate home / away models (v3) and
Elo + opponent-adjusted corners (v4); the single total model with corner and shot features stays best.

## Markets

All goal markets come from one score matrix: `Pois(i; λ_home) · Pois(j; λ_away)`, with the home-win / draw /
away-win regions rescaled to the classifier probabilities, so 1X2, double chance, totals 1.5 / 2.5 / 3.5,
BTTS, exact scores and handicaps agree with each other.

### Handicap

* **Asian handicap, half lines** (±0.5, ±1.5, ±2.5): two outcomes, no refund — `HANDICAP_<line>`.
* **Asian handicap, whole lines** (±1, ±2): win / **refund (push)** / lose — the stake is returned when the
  result lands exactly on the line. FootPredict shows P(win), P(refund) and P(lose); EV =
  P(win)·odds − (1 − P(refund)).
* **European 3-way handicap** (whole lines, home / draw / away after the handicap) is a different market with
  different prices: stored separately as `EHANDICAP_<line>` and never mixed with the Asian one.
* Quarter lines (±0.25, ±0.75) are not supported.

Settlement: `WON`, `LOST` or `PUSH` (refund, profit 0, not a staked bet in ROI and not counted in the hit rate).
Stored v4 whole-line rows were European handicaps and were renamed by `scripts/migrate_v5_handicap.py`.

## Main and Risk predictions

Both exist for every match with model probabilities and are shown side by side on Match Details (Main green,
Risk orange). Neither ever invents a price: "effective odds" are the real odds when they exist, otherwise the
fair odds 1/p, used only to rank.

* **Main** — candidates with probability 40–85 % (no exact scores). Score = market reliability × probability ×
  odds preference × (1 + 0.5·EV) for a real price, × 0.8 without one. The odds preference is 1 for
  **1.40–2.50** and decays smoothly outside (1.37 or 2.60 barely lose anything, 1.10 a lot), so a near-certain
  1.10 is not chosen for its hit rate and a big EV alone does not win.
* **Risk** — the most sensible higher-odds alternative: any selection except the Main one, anything that
  wins on exactly the same scores (e.g. "home −0.5" when Main is "home win") and any bet **against** Main
  (e.g. "over 3.5" when Main is "under 3.5"); probability ≥ 12 %, soft preference for odds **3.0–6.0**,
  **no EV requirement**. Validation 2024/25: a Risk for every match, average odds 3.5, hit rate 28 %, ROI
  −5.9 % (92 % with a real price); test season −5.8 % (v4 rule −12.2 %). Most Risk predictions are draws —
  the outcome the 1X2 model never names as the most likely but prices well.
* The weights were chosen on the validation season only (`scripts/decision_study.py`: 36 Main and 72 Risk
  variants, real Bet365 prices). Main ROI −3.6 % vs −3.7 % for the v4 rule — the same within noise; on the test
  season the new rule gave −6.7 % vs −4.9 % (≈2 standard errors, and the test season cannot be used to choose).
  No rule beats the bookmaker margin.
* **EV** = probability × real odds − 1 (with the refund term for Asian whole lines): a theoretical edge.

## History, settlement and ROI

**Pre-match versions.** A prediction is created while the match has not kicked off (UK time). Every later
pre-match refresh (new data or odds) is a new **version** with its generation time; all versions are kept in
`local_data/predictions/versions.parquet`, and the history and ROI use the **last version before kick-off**.
After kick-off nothing is created or changed; a price collected after kick-off is never used as a pre-match
price; a postponed match gets a new version for its new kick-off.

**One prediction history.** Prediction History, Leagues and Analytics show one history of the current season:
per match one Main and one Risk — the prediction saved before kick-off when it exists, otherwise the
production model's prediction rebuilt from pre-match data for an early-season match that was not published
in advance (`unified_history`). A match is never counted twice; the origin of each row (`source`, `origin`,
`odds_origin`, generation / reconstruction time) stays in the data and is explained on Model Analysis. The
test-season evaluation (2025/26) stays on Model Analysis (*Historical Model Testing*).

**Completing stored predictions** (`src/prediction/history_repair.py`, run by every pipeline run and by
`scripts/restore_recorded_odds.py`): a prediction stored without a price gets the last real OddsPapi quote
before kick-off from the archive (`odds_origin = "archive"`), and EV and profit are computed from it; a
match recorded before the Risk rule existed gets its Risk from the same stored probabilities and pre-match
prices (`origin = "risk_reconstructed"`). Selection, probability, model version and generation time of a
stored prediction are never changed, and a Main is never re-chosen.

Stake 1 unit with a real price: win `odds − 1`, loss `−1`, refund / void `0` (not staked).
**ROI = net profit / number of staked predictions × 100**; the hit rate counts won / lost predictions (with or
without odds). Highest / lowest ROI market follows the active filters; below 30 priced predictions it is marked
"Small sample".

## Website

* **Header** — football mark + Foot**Predict** (link to Matches; favicon from the same mark; the tab is always
  called FootPredict), navigation, a compact *Search…* field (results while typing — exact and starting matches
  first —, arrow keys, Enter, Esc) and theme switch. All dates and times are in the browser's time zone (Europe/Kyiv when
  the browser does not tell).
* **Matches** — leagues, date strip, club badges, 1X2 + totals with real odds (larger, higher-contrast prices).
* **Match Details** — score; **Main (60 %) and Risk (40 %) side by side**, equal height; *Why …?* — one card:
  the model probability, 3–5 factors with both teams' numbers and each factor's share of the model's reasoning
  (|SHAP| share of the model output that market is derived from; no shares for exact scores), the recent record
  for that exact market and one summary line; *Why this risk prediction?*; *Explain another market*; markets
  (Asian handicap: priced lines only — half lines *Selection · Win probability · Odds*, whole lines
  *Selection · Win · Refund · Lose · Odds*);
  team comparison, form, H2H, rest days.
* **Prediction History** — one history; filters Period (presets, a specific month / year, custom dates),
  Prediction type, League, Team or match (market under *More filters*); one set of figures; summary by day, week
  (Mon–Sun interval) or month (12 rows, *Show all*); scores as 2:1.
* **Leagues** — season selector drives table, matches (in the visitor's time zone) and FootPredict statistics
  of that season from the same history.
* **Analytics** — the same history; highest / lowest ROI market (from 15 real-odds bets, sample size in the tooltip); profit in units (*Profit · units*, stake 1 unit); six charts:
  cumulative profit, ROI and hit rate over the last 20 / 50 / 100 bets or cumulative, ROI by market, ROI by
  league (full width, 12 largest samples, *Show all*), hit rate by market (sample sizes on hover, small
  samples faded).
* **Model Analysis** — test-season metrics with explanations, draws, calibration, confusion matrix (of the outcome rule really in use, v6.1), model
  features (SHAP chart, gain in an expander, searchable feature dictionary — five most influential groups,
  *Show all*), hyperparameter search, derived markets, *Historical Model Testing*.

Club badges: URLs from API-Football team data (`scripts/build_team_logos.py`, map in
`local_data/teams/logos.json`; images are not stored in the repository), shown unmodified and small; a neutral
shield is shown when no badge is known. Badges are the clubs' trademarks. Coverage: 394 of 400 clubs; missing:
Airdrie Utd, Queen of Sth, Celta B, Sociedad B, OFI Crete (no unambiguous API-Football team).

### Design versions and rollback (v6.1)

The look is versioned in `src/ui/theme.py` (`DESIGNS`): **v6.1** (default) — graphite-green dark theme
(`#101820` / `#1B292D`, accent `#269D7D`), warm light theme (`#F5F6F3`, accent `#167C66`), IBM Plex Sans for
headings and navigation, Source Sans 3 for text and tables, headings at weight 600–700; **v6** — the previous
look (navy, Inter, weight 800), kept unchanged. Main stays green, Risk amber, profit green, loss red.

Rollback to v6 (no switch is shown on the site):

```bash
python scripts/use_design.py v6      # sets UI_DESIGN in src/config.py and the widget colours in .streamlit/config.toml
python scripts/use_design.py v6.1    # back to the new look
```

Without editing files, the environment variable or Streamlit secret `FP_DESIGN=v6` switches the page styles.

### What a visitor does not see (v6.1)

Streamlit's own controls are hidden: main menu, deploy / fork buttons, run indicator, decoration bar, footer.
On Streamlit Community Cloud the app runs inside a hosting page served from the same address; the app's page
script hides that page's corner badges ("Hosted with Streamlit" and the creator's avatar) and keeps the tab title
*FootPredict* (`HIDE_CLOUD_BADGES` in `src/ui/prefs.py`). The owner's *Manage app* button is visible only to the
signed-in owner. If Cloud ever served the hosting page from another address the browser would block the script
and only those badges would come back — the remaining option would be self-hosting the same app (e.g. a Docker
container), which v6.1 does not do. The date picker is kept English in any browser language (the page reports
British English to it; dates stay DD.MM.YYYY).

### Design v6.2, the logo and Streamlit branding (v6.2)

- **Design v6.2** (default): a more neutral dark background (#131618) and off-white (#f3f4f2), calmer and fewer
  greens (a readable green for text, a darker one behind white text), secondary text that is no longer drawn at
  Streamlit's 60 % caption opacity, club names in tables as strong text instead of green links, a rule under page
  and section titles, less rounded cards. Every visible text reaches WCAG 4.5:1 (large text 3:1) in both themes:
  `python scripts/ui_contrast_audit.py --out <file>` measures it in a real browser (`reports/v6_2/data/contrast_*.json`:
  v6.1 had 192 texts below the threshold in the dark theme and 26 in the light one, v6.2 none). Rollback: `python scripts/use_design.py v6.1`
  (or the secret `FP_DESIGN=v6.1`); v6 also stays available.
- **Logo**: a click anywhere on it opens Matches (today, all leagues) inside the app — `st.switch_page`, no page
  reload, theme and language kept; on Matches it also clears a chosen day / league.
- **Charts**: the shared chart helper no longer overrides each chart's margins; the left margin fits the longest
  label (Plotly's automargin did not widen it inside Streamlit), ROI values sit in a column right of the bars,
  long feature names wrap. `tests/e2e/test_v62.py` checks at 1920×1080, 1366×768 and 125 % that no chart text
  leaves its chart or overlaps an axis label.
- **Streamlit Cloud branding** — measured in a real browser on the deployed app (November 2026): the hosting page
  draws "Hosted with Streamlit" and the creator's avatar from about 4 s after the request until the app's own
  script hides them about 3–4 s later. With `?embed=true` the hosting page draws a "Built with Streamlit ·
  Fullscreen" bar instead, at the same moment. The hosting page belongs to Streamlit and is drawn before any code
  of the app runs, so on Community Cloud this short flash on a full page load (first visit, Ctrl+R / Ctrl+F5)
  cannot be prevented; moving inside the app (menu, logo) no longer reloads the page and shows nothing.
  Removing it needs a host that serves the app directly, without a wrapper page — the same Streamlit app, no
  rewrite: a Docker container on Render (free tier sleeps after 15 min without traffic, ~30–60 s to wake), Hugging
  Face Spaces (free CPU sleeps after 48 h; free-tier rules changed in 2026 — check before relying on it), Google
  Cloud Run (scales to zero, cold start) or a small VPS (always on, a few euros a month; a reverse proxy can also
  insert the page styles into the first HTML, so even Streamlit's own start-up screen never shows). The hosting
  is not changed without the owner's decision.

### Design v6.4 (v6.4)

- **Default: v6.4g**, the green variant described below (chosen by the owner on 02.12.2026).
- **Design v6.4** moves away from the generic dashboard look: a near-black graphite background (#121417)
  and a warm off-white light theme (#f6f5f1); one signature colour, scoreboard yellow (#f2c230, dark ochre for text in
  the light theme), with green / red kept only for won / lost; Rubik for text, headings, scores and key numbers (chosen
  on 02.12.2026 over Barlow, Oswald + Roboto, Saira and Titillium Web — `reports/v6_3/design/fonts/`); sentence case
  instead of small letter-spaced capitals; flat blocks with square corners
  and no gradients (Main / Risk / explanation cards marked by a coloured top edge); key figures as a scoreboard row;
  matches as rows of a fixtures list under a league band; a text-only top menu; the selected controls in yellow
  with dark text. Every text keeps ≥ 4.5:1 in both themes (`reports/v6_3/data/contrast_v64.json`).
  The football mark and the tab icon are recoloured to match (a yellow ball with graphite patches,
  `assets/footpredict-mark-v64-*.svg`, `assets/favicon-v64*`). **v6.4g** is the same design with the logo's green
  (#16a34a, dark text on it) as the signature colour and the original green mark: `python scripts/use_design.py
  v6.4g` (contrast `reports/v6_3/data/contrast_v64g.json`). Rollback: `python scripts/use_design.py v6.3` (or the
  secret `FP_DESIGN=v6.3`).

### Design v6.3 (v6.3)

- **Design v6.3** (default): a deeper blue-graphite dark theme (#0d1722, surfaces #14212f / #1a2a3b) with a
  teal-green accent and a warm gold for Risk instead of the near-monochrome v6.2 grey; the light theme is the v6.2
  one. No rules under page and section titles (a short accent mark before section titles instead). Every text
  colour keeps ≥ 4.5:1 on every surface. Rollback: `python scripts/use_design.py v6.2` (or `FP_DESIGN=v6.2`); the
  older designs stay available.
- **Flags** next to league names (Matches list and league headers, the country labels of the league menu, the
  Leagues header, the team header): inline SVG (`src/ui/flags.py`), so they look the same on every system;
  England and Scotland have their own flags.
- **Main result on Matches**: a finished match shows a small plaque "✓ MAIN WON" / "✕ MAIN LOST" / "↺ MAIN REFUND"
  from the same history as Prediction History (recorded predictions and current-season reconstructions alike);
  nothing for an unplayed, voided or unpredicted match. Five variants were compared in both themes at 1920×1080 and
  1366×768 (`reports/v6_3/design/README.md`, `python scripts/ui_main_mark_variants.py`).
- **Why this prediction?**: factor values say who is ahead, by how much and in what unit ("Burgos +108 Elo
  points", "Leganes expected result: 0.35 / 1", "Sunderland 20th · Chelsea 4th") — `src/explain/evidence.py`; the
  numbers and the direction of influence are unchanged. The long note on older predictions is gone: a prediction
  made before inputs were stored is explained only when its own model version, given the rebuilt pre-match row,
  returns the stored prediction (`src/prediction/inputs.reproduces`; 884 of 936 such predictions); otherwise the
  card keeps the stored outputs and the recent form and shows no factor shares.
- **Leagues / Teams**: a league header with its flag, badges in the league table; a team header with badge, flag,
  league, season, last five results and table position; Trends legends no longer cut ("Conceded") and hover values
  with at most two decimals. **Analytics**: hit rate and ROI side by side on top, then cumulative profit and ROI by
  market. **Model Analysis**: room for two-line feature names, a gap between labels and the confusion matrix.
  Prediction History is unchanged. Before / after screenshots: `reports/v6_3/screenshots/`.

## ML research: alternative models (not used by the website)

`experiments/model_comparison/` compares, under identical conditions, the current XGBoost, XGBoost with a larger
search, CatBoost, LightGBM, logistic / Poisson / negative-binomial regression, direct market models (BTTS,
over 1.5 / 2.5 / 3.5, corners over 9.5) and ensembles. Walk-forward folds: for each evaluated season *s* every
algorithm is tuned on seasons < *s*−1 vs *s*−1, refitted on all seasons < *s* and scored on *s*; winners are
chosen on 2023/24 and 2024/25 (2025/26 is reported only — it was looked at in v1–v4). Differences are checked
with a paired bootstrap over matches. Nothing here changes the production model.

```bash
pip install -r requirements-research.txt
python -m experiments.model_comparison.run            # ~1.5 h on 14 cores (--quick: smoke test)
python -m experiments.model_comparison.report         # -> experiments/model_comparison/report/model_comparison.html
python experiments/xgb_v5/study.py                    # v5 study of the current XGBoost (Elo, draws, …)
```

Results (log loss / Poisson deviance, selection folds, bootstrap vs XGBoost):

* **1X2**: CatBoost best on average, not significantly better; LightGBM significantly worse; all within ±0.002.
* **Home goals**: LightGBM significantly better (−0.002 deviance); Poisson regression close.
* **Away goals / corners**: Poisson regression best on average, not significant; negative-binomial regression worse.
* **Bigger XGBoost search**: identical results — the hyperparameter search had converged.
* **BTTS / totals**: probabilities from the score matrix are as good as direct market models; direct models
  are almost always consistent (P(over 3.5) ≤ P(over 2.5) violated in < 0.02 % of matches) and a monotone repair
  is included.
* **Draws**: every algorithm names a draw in < 4 % of matches; none recognises draws better without losing
  probability quality.
* ROI at real Bet365 prices is negative for every system and changes more between seasons than between models.

Recommendation for a next iteration: LightGBM (or Poisson regression) for the goal models is the only change
with a statistically clear gain; it is small. Nothing is adopted without a separate decision.

## Installation

Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## API setup

1. Register at <https://dashboard.api-football.com/register> (free plan) and copy the API key.
2. Register at <https://oddspapi.io> (free plan) and copy the API key.
3. Optional fallback: <https://the-odds-api.com> (free plan).
4. Copy `.env.example` to `.env` (never commit `.env`) and fill in:

   ```
   API_FOOTBALL_KEY=your-api-football-key
   ODDSPAPI_KEY=your-oddspapi-key
   ODDS_API_KEY=your-odds-api-key
   ```

5. Run `python scripts/run_pipeline.py --mode results` (free) or `--mode odds` (uses the odds quotas).
6. For the cloud update (GitHub Actions) add the same values as GitHub repository secrets
   (Settings → Secrets and variables → Actions).

Without keys the pipeline still works with Football-Data only (results, fixtures and Bet365 prices for
1X2, total 2.5 and half-line handicaps).

## Updating and retraining

```bash
python scripts/run_pipeline.py --mode results              # fixtures + results, 0 Odds API credits
python scripts/run_pipeline.py --mode odds --credit-budget 30   # + real odds within the budget
python scripts/run_pipeline.py --mode full                 # both
python scripts/run_pipeline.py --mode odds --odds-league E0          # one league
python scripts/run_pipeline.py --mode odds --odds-date 2026-10-18    # one match day
python scripts/run_pipeline.py --mode odds --odds-match <match_id> --force   # re-price one match
python scripts/oddspapi_history.py                         # dry run: estimate for season 2026/27
python scripts/oddspapi_history.py --go                    # download it (resumable)
python scripts/oddspapi_history.py --report                # coverage per league and market
python scripts/run_pipeline.py --offline                   # local files only
python scripts/odds_credits.py                             # credits left (no API call)
python scripts/retrain_models.py                           # retrain the four models (≈1 h)
python scripts/decision_study.py                           # re-run the validation study of Main / Risk
python scripts/regenerate_predictions.py                   # re-apply the rules without retraining
python scripts/restore_recorded_odds.py --go               # archived prices + missing Risk predictions
python -m experiments.v6_research.run --all                # the v6 model research (experiments/v6_research)
python scripts/v6_audit.py --out reports/v6/audit_after.json   # price coverage and history audit
python scripts/build_report.py                             # reports/FootPredict_v6_Research_Report.pdf
```

* `run_pipeline.py` updates data and predictions; it never retrains. Order: providers → Football-Data →
  features → settlement → predictions of matches that have not kicked off.
* `retrain_models.py` re-tunes and refits the models; run it when a season ends (the split moves forward) or
  after a few hundred new results, then `decision_study.py`.

### GitHub Actions and deployment

The deployed app (Streamlit Community Cloud) is built from `main`. `.github/workflows/update-data.yml` runs
**every day at about 03:17 Kyiv time** in `full` mode: one cron line written in the `Europe/Kyiv` time zone
(off the full hour, when GitHub often drops scheduled runs). On the spring clock change 03:17 does not exist
and GitHub starts the run at the next valid time (about 04:00); on the autumn change 03:17 happens twice, and
the "Once a day" step skips the repeat because the last daily run's Kyiv date is committed in
`local_data/daily_run.json`. A run that GitHub starts late still runs.
It can also be started by hand (*Actions → Update data and predictions → Run workflow*) with the mode —
`results` (free), `odds`, `full` or `history` (the OddsPapi archive of played matches: download, then — on
the newest `main` — add the archive, complete stored predictions and regenerate the season backtest; the
archive is also kept as a run artifact) — and optionally one league, one day or one match and *force*. Secrets:
`API_FOOTBALL_KEY`, `ODDSPAPI_KEY`, `ODDS_API_KEY`; optional variable `ODDS_API_FALLBACK`. It commits the new
data to `main`, writes the run summary and the quotas to the job summary, and Streamlit redeploys. A local checkout is synchronised with `git pull`;
`E2E_BASE_URL=<app url>/~/+ pytest tests/e2e --e2e -k sync` checks that the deployed app serves the same data.

#### Daily update time (v6.2)

GitHub starts scheduled workflows late under load: in November 2026 the 03:17 run was created at 09:15–10:02
Kyiv time every day (6–7 hours late; with the earlier 11:17 schedule the delay was 3–12 hours). The cron line
and its time zone are right — the delay is GitHub's queue, and GitHub may even drop a scheduled run.
For a run at the exact time an outside scheduler can start the same daily update; the cron stays as the
fallback and the "Once a day" step lets only the first daily run of a Kyiv date through:

1. Create a fine-grained personal access token for this repository only with **Actions: Read and write**
   (it can start workflows; it cannot change code).
2. In a free cron service (e.g. cron-job.org) add a job at 03:17 Europe/Kyiv:
   `POST https://api.github.com/repos/<owner>/PredictionSystem/actions/workflows/update-data.yml/dispatches`
   with headers `Authorization: Bearer <token>`, `Accept: application/vnd.github+json` and the body
   `{"ref": "main", "inputs": {"mode": "full", "daily": true}}`.
   (A `repository_dispatch` with `{"event_type": "daily-update"}` is accepted as well.)

Nothing changes without this: the run then keeps arriving whenever GitHub starts it.

### Data diagnostics and checks (v6.1)

Every pipeline run writes what each source really delivered to `local_data/api/diagnostics/last_run.json`
(appended to `history.csv`) and to the GitHub Actions summary, e.g.
`API-Football: 4 requests · 126 fixtures returned · 92 in our leagues · 90 matched · 21 finished (6 new results)` —
requests, HTTP statuses, API errors (e.g. a suspended account), records returned / matched / skipped with the
reason, new fixtures and results, new and updated quotes, quotas and duration; Football-Data files report
changed / unchanged files, new results and which statistics and price columns each league's file has.
After settlement the history invariants are checked (`src/analytics/invariants.py`: one Main and one Risk per
match, no prediction counted twice, real named bookmaker prices quoted before kick-off, results equal to the
match, ROI from bets only, Leagues adding up to the History) — problems are reported, never silently deleted.

v6.1 data fixes: verified OddsPapi ids for Barcelona (2817) and Espanyol (2814); tournament lookup that ignores
accents (Türkiye) and asks OddsPapi's billable tournament list at most monthly, keeping the country's tournaments
in `local_data/api/oddspapi/tournament_candidates.json`; Football-Data fixture names mapped to the results
spelling ("KV Mechelen" → Mechelen); a moved match counted once (the prediction for the date it was played); a
club booked twice on one day counted once; Football-Data market averages replaced by a real bookmaker quote or no
longer counted as bets (`replaced_average_odds` keeps the average). The Odds API stays off; the repository
variable `ODDS_API_LEAGUES` (e.g. `T1`) would allow it for named leagues only.

### Data diagnostics and history fixes (v6.2)

- Every source is timed on its own (API-Football, OddsPapi, The Odds API, Football-Data) and so is every step
  (features, settlement, history repair, predictions, checks); the summary ends with a `Timing:` line.
  In v6.1 the "API-Football" time also contained the OddsPapi requests.
- Lines also give the requests answered OK, OddsPapi's billable requests and the leagues a source really updated.
- Settled predictions are counted per match and per role: matches, Main, Risk, market forecasts, refunds, voids.
- `local_data/api/diagnostics/waiting.csv`: every past match with unsettled predictions and why — waiting for
  Football-Data's corner statistics (API-Football gives goals only), postponed or cancelled
  (API-Football's status, now kept in `api/api_football/not_played.csv`), moved to another day, or no result
  from any source yet — with the date after which it is voided.
- Clubs of upcoming matches without any played match in the data are named (the "KV Mechelen" spelling of
  November 2026 made three predictions without team history).
- A prediction for a date that never got a result loses to the one for the day the match was played, also when
  a match moved to an earlier day (Nice – Rennes 30.10.2026). A result that a source later withdrew
  (Tenerife – Andorra, reported 2–2 by API-Football for one day) sends the prediction back to waiting
  (`reopened_at`); it is voided if no result follows.
- A void or refund without a real price has no profit (it was no bet).
- Every new prediction stores the models' inputs (`local_data/predictions/inputs.parquet`: match, generation
  time, kick-off, model version, feature-set id, the raw input values). *Why this prediction?* explains a
  stored prediction with these inputs, so a finished match shows the explanation of the probability that was
  published; older predictions are explained with current data and say so.
- Every stored Main / Risk price carries `odds_timing` (`src/prediction/price_timing.py`, recomputed each run):
  recorded with the prediction; on offer at prediction time but added later; a closing price published after the
  prediction; a retrospective prediction's closing price. Times are compared in UTC (predictions are stored in UTC,
  quotes in UK time). The price tooltip says which it is, Football-Data prices show no quote time (the files have
  none), and History adds the ROI of prices that were on offer when the prediction was made.
- Fixes found by the v6.2 data-quality and research studies: a passing misspelling in the current results files
  is harmonised like one in the fixtures file; FC Edinburgh (2022/23) is Edinburgh City; a price feed's fixture row
  never turns a played match back into a fixture; a stale `team_id_conflicts.csv` is removed; three API-Football
  spellings (OFI, Vicenza Virtus, Real Sociedad II) are matched; an unpriced whole handicap line is judged at its
  break-even price with the refund, (1 − P(refund)) / P(win), instead of 1 / P(win).

### Hosting without the Streamlit wrapper (v6.3)

The branding flash on a full page load comes from Streamlit Community Cloud's wrapper page and cannot be removed
there (see v6.2 above). The repository now has a `Dockerfile` that serves the same app directly: built and checked on
18.11.2026 — health check OK, the pages load with their data, no "Hosted / Built with Streamlit" text at any moment
of the load, `.env` is not in the image (`.dockerignore`). Image ≈ 2.7 GB; the app uses ≈ 630 MB of memory after
every page has been opened, so a host needs about 1 GB:

- **Hugging Face Spaces** (Docker space, free CPU tier with 16 GB): create a Docker Space, push this repository to it
  (the Space needs `sdk: docker` and `app_port: 8501` in the README header of the Space); it sleeps after 48 h without
  visitors. The daily data still lands in GitHub; mirror `main` to the Space (a push or a sync action).
- **Google Cloud Run**: `gcloud run deploy footpredict --source . --memory 1Gi --allow-unauthenticated`; scales to zero
  (a cold start of a few seconds), needs a billing account (the free tier covers a small diploma site).
- **A small VPS** (≈ 1–2 GB RAM, a few euros a month): `docker build -t footpredict . && docker run -d -p 80:8501
  --restart unless-stopped footpredict`, plus a cron `git pull && docker build && docker restart` after the daily
  update. Render's free and starter plans (512 MB) are too small for this app.

Moving the site needs the owner's account on the chosen host; Streamlit Cloud keeps working meanwhile.

### Data checks and v6.3 research (v6.3)

- **Checks after the daily update** (`src/analytics/data_checks.py`, run in the pipeline's `checks` step, examples in
  `local_data/api/diagnostics/data_checks.json`; nothing is repaired or dropped): a match stored twice, home and away
  swapped between rows, a played match without a score or an unplayed one with a score, a played match dated in the
  future, a provider result the match table does not use, impossible statistics (negative counts, > 15 goals for a
  side, > 35 corners, shots on target above shots, corners of one side only), impossible prices, a recorded
  prediction generated after kick-off, a settled status that does not follow from the result, and a pre-match
  feature that counts more matches than were played before. First run (18.11.2026): seven Football-Data matches with
  more shots on target than shots (one in 2026/27, Fiorentina – Atalanta); nothing else.
- **Waiting matches**: a match no source has a result for, whose prices stopped more than a day before kick-off, is
  reported as probably postponed (`waiting.csv`); the result is never invented, the match is voided after 21 days.
- **Research** — thirteen studies replay the whole season 2026/27 against the website's history (Baseline A) and
  production replayed (Baseline B) at two decision moments (`experiments/v6_3/README.md`), with the summary
  `reports/v6_3/FootPredict_v6.3_Research_Summary.pdf` and the index `reports/v6_3/README.md`. No research model or
  rule reached the adoption level, so production models and the Main rule are unchanged; the promising candidates
  are frozen (`experiments/v6_3/*/results/preregistration.json`). Four Main-rule candidates (TOTAL reliability 0.95,
  HANDICAP 1.035, EV weight 1.0, a 1.40 odds floor) are recorded every day next to production as forward shadows
  (`src/research`, `local_data/research/`); the website never reads them.

### Research reports (v6.1)

Six Russian research PDFs with their code and data: see `reports/v6_1/README.md`.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                                     # unit tests
python -m playwright install chromium
pytest tests/e2e --e2e                     # browser tests (starts the app)
E2E_BASE_URL=https://football-prediction-diploma.streamlit.app/~/+ pytest tests/e2e --e2e   # deployed app
```
