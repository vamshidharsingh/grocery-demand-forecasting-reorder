# 0011 — A dashboard instead of an API

Status: accepted
Date: 2026-12-14
Phase: 7 of 8

The brief's Phase 7 was "a FastAPI service plus a Streamlit dashboard". This phase
builds the dashboard and does not build the service. It also settles how the page
gets its numbers, which turns out to decide most of the rest.

## Decision 1 — no REST service

Phase 8 deploys to Streamlit Community Cloud, which runs one Python process serving
one Streamlit app. There is no second process to run a web service in and no public
port to reach it on. A FastAPI app would have been written, tested, documented and
then never called by anything, including the dashboard sitting next to it in the same
interpreter.

So the dashboard calls the project's own modules and its committed tables directly.
If a service is ever wanted, the work that would go into it — the loading, the
shaping, the formatting — is already factored out into `fresh/dashboard_data.py` and
would be a thin layer over the same functions.

`fastapi` and `uvicorn` come out of the dependency list with it. Keeping a dependency
for a thing that was decided against is how a requirements file grows without anyone
choosing to grow it, and Phase 8 has to install this list on a small cloud instance.

## Decision 2 — the dashboard reads committed artefacts and never computes

The page reads `reports/tables/*.csv` and `reports/tables/*_facts.json` and nothing
else. It does not load the dataset, fit a model, or run the simulator.

This is forced rather than preferred. `data/`, `models/` and `mlruns/` are gitignored,
so the host Phase 8 deploys to will have the repository and nothing else. A dashboard
that needed a parquet file would work on this laptop and fail on the only machine that
matters. It also keeps LightGBM, statsforecast, Optuna and MLflow off the page's
import path, so the app starts in about a second rather than importing a training
stack to draw a line chart.

The cost is that the page can only show what a run has already written down. That is
the next decision.

## Decision 3 — the dial moves between simulated settings, never between them

The one interactive thing on the page is the service-level dial: a visitor moves it
and watches cost, fill rate and waste respond. It is the project's main finding turned
into something that can be felt rather than read.

It is driven by `simulation_sweep_eval.csv`, which holds the held-out week priced at
each of eight to ten settings per rule. The control is a slider that **snaps to those
settings**, not a continuous one that interpolates between them.

A continuous slider would be smoother and would be lying. A cost read off a straight
line drawn between two simulated points is a number no run produced, and this project
has a rule against those. Snapping also makes the shape of the curve the point: the
reader sees that the trough is real and sits where it sits, rather than seeing a line
that a UI drew.

The same rule rules out the two sliders `configs/supply.yaml` muses about in its
comments — shelf life and lead time. Changing either means re-running the simulator,
which this page cannot do, and no sweep of them is committed. They are shown as the
assumptions they are instead.

## Decision 4 — the honesty survives into the UI

Four things in this project are easy to state and easier to quietly drop when the
audience is a recruiter rather than a reviewer. All four are on the page, in plain
words, where they belong rather than in a footnote:

- **The settings were fitted on three earlier weeks and the evaluation week was read
  once afterwards.** It is in the headline sentence — "a week the fitting never saw" —
  and again under "How this was tested".
- **The tuned case pack is reported and not adopted**, because changing a pack size is
  a purchasing negotiation rather than a setting this system can turn. It gets its own
  card, titled "Reported, not adopted".
- **The newsvendor rules are cheapest below the quantile calibration floor**, so that
  optimum is an extrapolation. It gets the card beside it, titled "Measured, not
  relied on", and the dial itself adds a line when a visitor turns it below the floor.
- **Costs are ratios, not currency.** No figure on the page carries a currency symbol,
  the headline says so, and a test asserts it.

A fifth is structural: no number is typed into the page. Every figure comes out of a
function in `fresh/dashboard_data.py` that reads it from an artefact, and
`test_no_result_is_typed_into_the_page` fails if a headline figure appears in the
source of either dashboard module. The house rule is that a number shown was produced
by a run; this is the cheapest way to keep it true as the page is edited.

## Decision 5 — Altair, and titles in HTML

Charts are Altair, which ships with Streamlit, renders as vector, and gives tooltips
without a plotting server. The report figures stay matplotlib: they are exported as
PNG for the README and have different constraints. Both read their colours from
`fresh/charts.py`, so a visitor arriving from the README sees the same rule in the
same colour.

**Chart titles and captions are HTML above and below the chart, not Vega titles.** A
Vega title is a single line and is clipped with an ellipsis when the chart is narrow,
which is exactly the width at which a reader most needs the takeaway. Each chart sits
in a keyed Streamlit container — `st.container(key=...)`, which yields a `.st-key-…`
class — so the title, the chart and the one-line description are drawn as one card
and the text wraps inside it at 375 px as readily as at 1440 px.

## Decision 6 — `streamlit_app.py` at the root is three lines

Streamlit Community Cloud looks for an entry script, conventionally at the repository
root, and the two sibling projects in this portfolio put it there. This one does too,
and it does nothing but import `fresh.dashboard.main` and call it. The page itself is
an ordinary importable module, which is what lets the tests exercise it: the reading
layer is tested directly against synthetic tables, and the page is run end to end
through Streamlit's own `AppTest` against the same fixtures. No test touches the real
dataset or the real result tables.

`fresh dashboard` serves it locally and `make dashboard` calls that. Neither joins
`make all`: a server does not terminate, and a target in `all` that never returns
would break the one contract this project has.

## What this does not establish

- **The page shows one week.** Every figure on it comes from the five-day held-out
  week, with the fitting weeks visible only through the settings they chose. A
  visitor cannot explore the folds, because the folds are a methodology detail rather
  than a result.
- **Nothing on the page is live.** It is a record of runs that have happened, not a
  system watching a shelf. The wording says "was" and "took" rather than "is".
- **The dial is a single setting for all 50,000 store-products**, inheriting the
  limitation ADR 0010 recorded. A per-category dial would need a per-category sweep,
  and the category ids have no published names to label it with.
- **No part of this measures whether the dashboard persuades anyone.** It is built
  against a written specification of what a non-technical reader needs; that
  specification is a judgement, not a finding.
