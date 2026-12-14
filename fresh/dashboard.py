"""The Streamlit dashboard: the result of eight phases, for someone with 30 seconds.

Read in one line: fitting a single ordering setting on three earlier weeks took a
large share of the cost out of running the shelf on a week the fitting never saw.
The page is built around letting a visitor turn that setting themselves and watch
what it costs, because a dial you can move is more convincing than a number you are
asked to believe.

Everything shown is read from the committed result tables by `fresh/dashboard_data.py`.
Nothing here retrains, re-simulates or touches the raw dataset, so the app runs on a
host that has only this repository.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import altair as alt
import polars as pl
import streamlit as st

from fresh import charts
from fresh import dashboard_data as data
from fresh.dashboard_data import (
    COST_PART_COLOURS,
    COST_PARTS,
    DEFAULT_TABLES,
    POLICY_COLOURS,
    Dial,
    DialPoint,
    Headline,
    Layer,
    PolicyRow,
    as_cost,
    as_count,
    as_cover_phrase,
    as_percent,
    as_setting,
)

PAGE_TITLE = "Fresh Grocery Demand Forecasting and Reorder Engine"
SUBTITLE = (
    "Recovers the demand that empty shelves hide, forecasts it as a range, and turns "
    "that into tomorrow's order for 50,000 store-products"
)
AUTHOR_NAME = "Vamshidhar Singh"
AUTHOR_GITHUB = "https://github.com/vamshidharsingh"
AUTHOR_LINKEDIN = "https://www.linkedin.com/in/vamshidhars1/"
DATA_SOURCE = "FreshRetailNet-50K (Dingdong Inc), CC BY 4.0"
DATA_SOURCE_URL = "https://huggingface.co/datasets/Dingdong-Inc/FreshRetailNet-50K"

# The banner runs navy to cyan across every project in this portfolio, so the three
# of them read as one body of work. The charts keep the project's own teal accent.
NAVY = "#0b1f3a"
CYAN = "#06b6d4"

# Arrows for the card chips. Plain glyphs rather than emoji, which render differently
# on every platform and read as decoration.
DOWN = "\u25bc"
UP = "\u25b2"

# Icons are CSS masks built from data URIs. `st.html` strips inline SVG, so a shape
# that has to survive into the page goes in as a mask on an empty element.
_ICONS = {
    "cost": "M3 17l6-6 4 4 7-7M21 8v5h-5",
    "fill": "M20 7L10 17l-5-5",
    "waste": "M4 7h16M9 7V5h6v2M7 7l1 13h8l1-13",
    "scope": "M4 5h16v5H4zM4 14h16v5H4z",
    "github": (
        "M12 2a10 10 0 00-3.2 19.5c.5.1.7-.2.7-.5v-1.8c-2.8.6-3.4-1.3-3.4-1.3-.5-1.2"
        "-1.1-1.5-1.1-1.5-.9-.6.1-.6.1-.6 1 .1 1.5 1 1.5 1 .9 1.5 2.3 1.1 2.9.8.1-.6"
        ".3-1.1.6-1.3-2.2-.3-4.6-1.1-4.6-5 0-1.1.4-2 1-2.7-.1-.3-.4-1.3.1-2.7 0 0 .8"
        "-.3 2.7 1a9.4 9.4 0 015 0c1.9-1.3 2.7-1 2.7-1 .5 1.4.2 2.4.1 2.7.6.7 1 1.6 1"
        " 2.7 0 3.9-2.4 4.7-4.6 5 .3.3.6.9.6 1.9v2.8c0 .3.2.6.7.5A10 10 0 0012 2z"
    ),
    "linkedin": (
        "M4.98 3.5a2.5 2.5 0 11-.02 5 2.5 2.5 0 01.02-5zM3 9h4v12H3zM9 9h3.8v1.7h.1c"
        ".5-1 1.8-2 3.7-2 4 0 4.7 2.5 4.7 5.8V21h-4v-5.8c0-1.4 0-3.2-2-3.2s-2.3 1.5"
        "-2.3 3.1V21H9z"
    ),
}
_STROKE_ICONS = ("cost", "fill", "waste", "scope")

# Every chart lives in a keyed container so the CSS below can draw it as one card.
CHART_KEYS = ("chart_dial", "chart_cost_split", "chart_matched_fill", "chart_layers")
_CHART_CARD_SELECTOR = ", ".join(f".st-key-{key}" for key in CHART_KEYS)


def _icon_css() -> str:
    rules = []
    for name, path in _ICONS.items():
        stroke = name in _STROKE_ICONS
        attrs = (
            'fill="none" stroke="black" stroke-width="2" stroke-linecap="round" '
            'stroke-linejoin="round"'
            if stroke
            else 'fill="black"'
        )
        svg = (
            "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'>"
            f'<path d="{path}" {attrs}/></svg>'
        ).replace('"', "'")
        uri = svg.replace("<", "%3C").replace(">", "%3E").replace("#", "%23")
        rules.append(
            f'.icon-{name}{{-webkit-mask-image:url("data:image/svg+xml,{uri}");'
            f'mask-image:url("data:image/svg+xml,{uri}");}}'
        )
    return "\n".join(rules)


CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {{ font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }}
#MainMenu, header, footer {{ visibility: hidden; }}
.block-container {{ padding-top: 1.5rem !important; padding-bottom: 2rem !important; max-width: 1180px; }}
.stApp {{ background: #f4f7f9; }}

.hero {{
  background: linear-gradient(135deg, {NAVY} 0%, {charts.ACCENT} 56%, {CYAN} 100%);
  border-radius: 20px; padding: 28px 34px 24px 34px; margin-bottom: 22px; color: #ffffff;
  position: relative; overflow: hidden;
}}
.hero::after {{
  content: ''; position: absolute; top: -55%; right: -12%; width: 380px; height: 380px;
  background: radial-gradient(circle, rgba(6,182,212,0.28) 0%, transparent 70%); border-radius: 50%;
}}
.hero-title {{ font-size: 1.55rem; font-weight: 700; line-height: 1.25; margin-bottom: 8px; position: relative; z-index: 1; }}
.hero-subtitle {{ font-size: 0.92rem; color: #cffafe; font-weight: 400; line-height: 1.5; position: relative; z-index: 1; }}
.hero-phase {{
  display: inline-block; margin-top: 14px; padding: 4px 12px; border-radius: 20px;
  background: rgba(255,255,255,0.14); color: #ffffff; font-size: 0.74rem; font-weight: 600;
  letter-spacing: 0.04em; text-transform: uppercase; position: relative; z-index: 1;
}}
.hero-by {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px 18px; margin-top: 18px;
  padding-top: 15px; border-top: 1px solid rgba(255,255,255,0.18);
  position: relative; z-index: 1;
}}
.hero-by .by {{ font-size: 0.85rem; font-weight: 600; color: #ffffff; }}
.hero-by a {{
  display: inline-flex; align-items: center; gap: 7px; font-size: 0.83rem; font-weight: 600;
  color: #cffafe !important; text-decoration: none !important;
}}
.hero-by a:hover {{ color: #ffffff !important; }}
.hero-by .logo {{
  width: 16px; height: 16px; background-color: currentColor;
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
  -webkit-mask-size: contain; mask-size: contain;
  -webkit-mask-position: center; mask-position: center;
}}

.headline {{
  background: #ffffff; border: 1px solid #dbe3e8; border-left: 5px solid {charts.ACCENT};
  border-radius: 14px; padding: 22px 26px; margin-bottom: 22px;
  box-shadow: 0 1px 3px rgba(15,23,42,0.05), 0 6px 18px rgba(15,23,42,0.04);
}}
.headline-main {{ font-size: 1.22rem; font-weight: 700; color: {charts.INK}; line-height: 1.45; margin-bottom: 8px; }}
.headline-support {{ font-size: 0.92rem; color: #475569; line-height: 1.6; }}

.kpi {{
  background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid #dbe3e8;
  border-radius: 16px; padding: 18px 16px 16px 16px; height: 100%;
  box-shadow: 0 1px 3px rgba(15,23,42,0.04), 0 4px 12px rgba(15,23,42,0.03);
}}
/* The headline card is the one number a reader should leave with, so it is the one
   card that is coloured. Every other card stays neutral or the emphasis means nothing. */
.kpi.win {{
  background: linear-gradient(135deg, #ffffff 0%, #effcf9 100%); border-color: #99f6e4;
  box-shadow: 0 1px 3px rgba(13,148,136,0.08), 0 6px 18px rgba(13,148,136,0.07);
}}
/* Cards in a row end level with each other even when one line of text wraps. */
div[data-testid="stHorizontalBlock"] {{ align-items: stretch; }}
div[data-testid="stColumn"] > div,
div[data-testid="stColumn"] [data-testid="stElementContainer"],
div[data-testid="stColumn"] [data-testid="stMarkdown"],
div[data-testid="stColumn"] [data-testid="stMarkdown"] > div,
div[data-testid="stColumn"] [data-testid="stMarkdownContainer"] {{ height: 100%; }}
.kpi-head {{ display: flex; align-items: center; gap: 9px; margin-bottom: 10px; }}
.kpi-icon {{
  width: 26px; height: 26px; flex: 0 0 26px; background-color: {charts.ACCENT};
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
  -webkit-mask-size: contain; mask-size: contain;
  -webkit-mask-position: center; mask-position: center;
}}
.kpi-label {{
  font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em;
  color: #64748b; line-height: 1.3;
}}
.kpi-value {{ font-size: 1.7rem; font-weight: 700; color: {charts.INK}; line-height: 1.15; }}
/* The unit sits under the number rather than beside it: beside it, a long unit wraps
   onto a second line on its own and reads as a stray word. */
.kpi-unit {{ display: block; font-size: 0.78rem; font-weight: 500; color: #64748b; margin-top: 3px; }}
.kpi-delta {{
  display: inline-block; margin-top: 10px; padding: 3px 10px; border-radius: 999px;
  font-size: 0.73rem; font-weight: 700; letter-spacing: 0.01em;
}}
.kpi-delta.good {{ background: #ecfdf5; color: {charts.GOOD}; }}
.kpi-delta.bad {{ background: #fef2f2; color: {charts.BAD}; }}
.kpi-delta.flat {{ background: #f1f5f9; color: #475569; }}
.kpi-meaning {{ font-size: 0.8rem; color: #475569; line-height: 1.5; margin-top: 10px; }}
{_icon_css()}

.section-title {{
  font-size: 1.1rem; font-weight: 700; color: {charts.INK}; margin: 30px 0 4px 0;
  padding-bottom: 10px; border-bottom: 2px solid #dbe3e8;
}}
.section-caption {{ font-size: 0.86rem; color: #64748b; line-height: 1.55; margin: 10px 0 14px 0; }}
.chart-note {{ font-size: 0.82rem; color: #475569; line-height: 1.6; margin: 2px 0 2px 0; }}

/* A chart, its title and its description as one card. Keyed containers are the way
   to style a real Streamlit container: a bare opening <div> in st.markdown is closed
   straight away, which draws an empty box and leaves the chart outside it. */
{_CHART_CARD_SELECTOR} {{
  background: #ffffff; border: 1px solid #dbe3e8; border-radius: 14px;
  padding: 18px 20px 14px 20px; margin-bottom: 18px;
  box-shadow: 0 1px 3px rgba(15,23,42,0.04), 0 4px 12px rgba(15,23,42,0.03);
}}
.chart-title {{ font-size: 1rem; font-weight: 700; color: {charts.INK}; line-height: 1.4; }}
.chart-sub {{ font-size: 0.83rem; color: #64748b; line-height: 1.55; margin: 5px 0 10px 0; }}

.action {{
  background: #ecfdf5; border: 1px solid #99f6e4; border-radius: 14px; padding: 20px 24px; margin: 6px 0 4px 0;
}}
.action-title {{
  font-size: 0.74rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: {charts.ACCENT}; margin-bottom: 8px;
}}
.action-main {{ font-size: 1.0rem; font-weight: 600; color: {charts.INK}; line-height: 1.5; margin-bottom: 8px; }}
.action-body {{ font-size: 0.88rem; color: #334155; line-height: 1.6; }}

.readout {{
  background: #ffffff; border: 1px solid #dbe3e8; border-radius: 12px; padding: 14px 16px; height: 100%;
}}
.readout-label {{ font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.04em; color: #64748b; }}
.readout-value {{ font-size: 1.35rem; font-weight: 700; color: {charts.INK}; line-height: 1.25; margin-top: 4px; }}
.readout-delta {{ font-size: 0.78rem; font-weight: 600; margin-top: 4px; }}
.readout-delta.good {{ color: {charts.GOOD}; }}
.readout-delta.bad {{ color: {charts.BAD}; }}
.readout-delta.flat {{ color: #64748b; }}

table.grid {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; table-layout: fixed; }}
table.grid th {{
  text-align: left; font-weight: 600; color: #475569; font-size: 0.74rem; text-transform: uppercase;
  letter-spacing: 0.04em; padding: 10px 10px; border-bottom: 2px solid #dbe3e8; word-wrap: break-word;
}}
table.grid td {{
  padding: 11px 10px; border-bottom: 1px solid #eef2f5; color: {charts.INK}; vertical-align: top;
  word-wrap: break-word; overflow-wrap: anywhere;
}}
table.grid td.num {{ font-variant-numeric: tabular-nums; white-space: nowrap; }}
table.grid tr.best td {{ background: #f0fdfa; font-weight: 600; }}

.note-card {{
  background: #ffffff; border: 1px solid #dbe3e8; border-radius: 14px;
  padding: 18px 22px; margin-bottom: 14px; height: 100%;
}}
.note-card h4 {{ font-size: 0.95rem; font-weight: 700; color: {charts.ACCENT}; margin: 0 0 8px 0; }}
.note-card p {{ font-size: 0.87rem; color: #334155; line-height: 1.65; margin: 0 0 8px 0; }}

div[data-testid="stExpander"] {{ border: 1px solid #dbe3e8; border-radius: 12px; overflow: hidden; margin-bottom: 12px; background: #ffffff; }}
div[data-testid="stVegaLiteChart"] {{ background: #ffffff; }}

.footer {{ text-align: center; padding: 26px 0 6px 0; }}
.footer-name {{ font-size: 1rem; font-weight: 700; color: {charts.INK}; margin-bottom: 4px; }}
.footer-author {{ font-size: 0.92rem; font-weight: 600; color: {charts.ACCENT}; margin-bottom: 6px; }}
.footer-meta {{ font-size: 0.8rem; color: #64748b; margin-bottom: 12px; line-height: 1.6; }}
.footer-links {{ display: flex; gap: 18px; justify-content: center; }}
.footer-links a {{
  display: inline-flex; align-items: center; gap: 7px; font-size: 0.86rem; font-weight: 600;
  color: {charts.INK} !important; text-decoration: none !important;
}}
.footer-links a:hover {{ color: {charts.ACCENT} !important; }}
.footer-links .logo {{
  width: 18px; height: 18px; background-color: currentColor;
  -webkit-mask-repeat: no-repeat; mask-repeat: no-repeat;
  -webkit-mask-size: contain; mask-size: contain;
  -webkit-mask-position: center; mask-position: center;
}}

@media (max-width: 640px) {{
  .hero {{ padding: 22px 20px; }}
  .hero-title {{ font-size: 1.22rem; }}
  .headline {{ padding: 18px 18px; }}
  .headline-main {{ font-size: 1.05rem; }}
  .kpi-value {{ font-size: 1.4rem; }}
  table.grid {{ font-size: 0.78rem; }}
  table.grid th, table.grid td {{ padding: 8px 6px; }}
}}
</style>
"""


# ── Reading the committed artefacts ────────────────────────────────────────


def _fingerprint(root: Path) -> tuple[float, ...]:
    """Cache key: the tables' modification times, so a rerun of the pipeline shows."""
    return tuple(
        (root / name).stat().st_mtime if (root / name).is_file() else 0.0
        for name in data.REQUIRED_ARTIFACTS
    )


@st.cache_data(show_spinner=False)
def _load(root_text: str, fingerprint: tuple[float, ...]) -> dict[str, Any]:
    """Everything the page needs, read once. `fingerprint` is part of the cache key."""
    del fingerprint
    root = Path(root_text)
    policies = data.policy_rows(root)
    return {
        "headline": data.headline(root),
        "policies": policies,
        "layers": data.layers(root),
        "matched_fill": data.matched_fill(root),
        "scope": data.simulation_scope(root),
        "pack": data.pack_note(root),
        "floor": data.floor_note(root),
        "model": data.model_note(root),
        # Only the rules the tuning record scored: a rule the committed sweep never
        # priced has no dial to turn, and the page offers no control it cannot drive.
        "dials": {row.policy: data.dial_points(row.policy, root) for row in policies},
    }


# ── Small pieces of markup ─────────────────────────────────────────────────


def _html(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def _section(title: str, caption: str) -> None:
    _html(f'<div class="section-title">{title}</div><div class="section-caption">{caption}</div>')


def _kpi(
    icon: str,
    label: str,
    value: str,
    unit: str,
    meaning: str,
    delta: str = "",
    tone: str = "flat",
    feature: bool = False,
) -> str:
    """One card. `delta` is the chip under the number: what it was before, and whether
    the move was in the good direction. `feature` marks the single card that carries
    the result, so the colour on the page means something."""
    chip = f'<div class="kpi-delta {tone}">{delta}</div>' if delta else ""
    classes = "kpi win" if feature else "kpi"
    return (
        f'<div class="{classes}"><div class="kpi-head">'
        f'<div class="kpi-icon icon-{icon}"></div><div class="kpi-label">{label}</div></div>'
        f'<div class="kpi-value">{value}<span class="kpi-unit">{unit}</span></div>'
        f"{chip}"
        f'<div class="kpi-meaning">{meaning}</div></div>'
    )


_FRACTIONS = {
    2: "a half",
    3: "a third",
    4: "a quarter",
    5: "a fifth",
    6: "a sixth",
    7: "a seventh",
    8: "an eighth",
    9: "a ninth",
    10: "a tenth",
    11: "an eleventh",
    12: "a twelfth",
}


def _fraction(part: float, whole: float) -> str:
    """ "An eighth" rather than "12.8%", rounded to the nearest whole fraction.

    Written out because a reader feels a fraction and skims a percentage, and computed
    from the run rather than typed. The article comes with the words, since "a eighth"
    is the kind of thing a reader notices and a writer does not.
    """
    if part <= 0.0 or whole <= 0.0 or part >= whole:
        return "a fraction"
    denominator = round(whole / part)
    return _FRACTIONS.get(denominator, f"one {denominator}th")


def _readout(label: str, value: str, delta: str, tone: str) -> str:
    return (
        f'<div class="readout"><div class="readout-label">{label}</div>'
        f'<div class="readout-value">{value}</div>'
        f'<div class="readout-delta {tone}">{delta}</div></div>'
    )


def _axis_y(title: str, **kwargs: Any) -> alt.Axis:
    """A long Y title lies flat above the labels rather than rotated beside them."""
    return alt.Axis(
        title=title,
        titleAngle=0,
        titleAlign="left",
        titleAnchor="start",
        titleX=0,
        titleY=-12,
        titleColor=charts.INK,
        labelColor=charts.MUTED,
        gridColor="#e5e7eb",
        **kwargs,
    )


def _axis_x(title: str, **kwargs: Any) -> alt.Axis:
    """X titles sit at the right-hand end so a narrow screen cannot clip the middle."""
    return alt.Axis(
        title=title,
        titleAnchor="end",
        titleColor=charts.INK,
        labelColor=charts.MUTED,
        gridColor="#e5e7eb",
        **kwargs,
    )


def _chart_card(key: str, title: str, subtitle: str, chart: Any, note: str, alt_text: str) -> None:
    """One chart with its title, its what-this-shows line and its description.

    The title and the caption are HTML rather than chart text so they wrap inside the
    card at any width. A Vega title is one line and is clipped with an ellipsis on a
    narrow screen, which is exactly where a reader most needs the takeaway.
    """
    with st.container(key=key):
        _html(f'<div class="chart-title">{title}</div><div class="chart-sub">{subtitle}</div>')
        st.altair_chart(chart, width="stretch", theme=None, alt=alt_text)
        _html(f'<div class="chart-note">{note}</div>')


# ── The charts ─────────────────────────────────────────────────────────────


def dial_chart(
    points: list[DialPoint],
    chosen: DialPoint,
    dial: Dial,
    tuned_setting: float | None,
    tuned_cost: float | None,
    shipped: DialPoint | None,
) -> alt.LayerChart:
    """Cost against the dial, with the week's cheapest setting visible as a trough."""
    frame = pl.DataFrame(
        {
            "setting": [point.setting for point in points],
            "cost": [point.cost_per_unit_demand for point in points],
            "fill": [point.fill_rate for point in points],
            "waste": [point.waste_rate for point in points],
        }
    )
    cheapest = data.cheapest_point(points)
    tooltip = [
        alt.Tooltip("setting:Q", title=dial.label, format=".3f"),
        alt.Tooltip("cost:Q", title="Cost per unit of demand", format=".4f"),
        alt.Tooltip("fill:Q", title="Demand met", format=".2%"),
        alt.Tooltip("waste:Q", title="Thrown away", format=".2%"),
    ]
    curve = (
        alt.Chart(frame)
        .mark_line(color=charts.ACCENT, strokeWidth=2.5, point=False)
        .encode(
            x=alt.X(
                "setting:Q",
                axis=_axis_x(dial.axis_title, tickCount=6),
                scale=alt.Scale(nice=False),
            ),
            y=alt.Y("cost:Q", axis=_axis_y("Cost per unit of demand (a ratio, not money)")),
        )
    )
    dots = (
        alt.Chart(frame)
        .mark_point(color=charts.ACCENT, filled=True, size=55, opacity=0.85)
        .encode(x="setting:Q", y="cost:Q", tooltip=tooltip)
    )
    marks: list[dict[str, Any]] = [
        {
            "setting": chosen.setting,
            "cost": chosen.cost_per_unit_demand,
            "kind": "Dial is here now",
        },
        {
            "setting": cheapest.setting,
            "cost": cheapest.cost_per_unit_demand,
            "kind": "Cheapest setting on this week",
        },
    ]
    if shipped is not None:
        marks.append(
            {
                "setting": shipped.setting,
                "cost": shipped.cost_per_unit_demand,
                "kind": "Setting before tuning",
            }
        )
    if tuned_setting is not None and tuned_cost is not None:
        marks.append(
            {
                "setting": tuned_setting,
                "cost": tuned_cost,
                "kind": "Fitted on three earlier weeks",
            }
        )
    order = [
        "Dial is here now",
        "Cheapest setting on this week",
        "Fitted on three earlier weeks",
        "Setting before tuning",
    ]
    kinds = [kind for kind in order if any(mark["kind"] == kind for mark in marks)]
    palette = {
        "Dial is here now": charts.INK,
        "Cheapest setting on this week": charts.GOOD,
        "Fitted on three earlier weeks": "#1d4ed8",
        "Setting before tuning": charts.MUTED,
    }
    shapes = {
        "Dial is here now": "circle",
        "Cheapest setting on this week": "diamond",
        "Fitted on three earlier weeks": "triangle-up",
        "Setting before tuning": "square",
    }
    flagged = (
        alt.Chart(pl.DataFrame(marks))
        .mark_point(filled=True, size=190, opacity=1.0, strokeWidth=0)
        .encode(
            x="setting:Q",
            y="cost:Q",
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=kinds, range=[palette[kind] for kind in kinds]),
                legend=alt.Legend(
                    title="Points worth knowing",
                    orient="bottom",
                    columns=2,
                    labelLimit=320,
                ),
            ),
            shape=alt.Shape(
                "kind:N",
                scale=alt.Scale(domain=kinds, range=[shapes[kind] for kind in kinds]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("kind:N", title="Point"),
                alt.Tooltip("setting:Q", title=dial.label, format=".3f"),
                alt.Tooltip("cost:Q", title="Cost per unit of demand", format=".4f"),
            ],
        )
    )
    chart = (
        alt.layer(curve, dots, flagged)
        .properties(
            width="container",
            height=330,
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=11, titleFontSize=11.5)
        .configure_legend(labelFontSize=11, titleFontSize=11)
    )
    return cast(alt.LayerChart, chart)


def cost_split_chart(points: list[DialPoint], dial: Dial) -> alt.Chart:
    """Where the money goes at each setting: empty shelves, write-offs, overnight stock."""
    rows: list[dict[str, Any]] = []
    for point in points:
        split = data.cost_split(point)
        for index, (key, part_label) in enumerate(COST_PARTS):
            rows.append(
                {
                    "setting": as_setting(point.setting, dial),
                    "order": point.setting,
                    "part": part_label,
                    "part_order": index,
                    "cost": split[key],
                }
            )
    frame = pl.DataFrame(rows)
    parts = [part_label for _, part_label in COST_PARTS]
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            x=alt.X(
                "setting:N",
                sort=alt.SortField("order"),
                axis=_axis_x(f"{dial.label} ({dial.unit})", labelAngle=0),
            ),
            y=alt.Y(
                "cost:Q",
                stack="zero",
                axis=_axis_y("Cost per unit of demand (a ratio, not money)"),
            ),
            color=alt.Color(
                "part:N",
                scale=alt.Scale(domain=parts, range=[COST_PART_COLOURS[part] for part in parts]),
                legend=alt.Legend(
                    title="What the cost is", orient="bottom", columns=1, labelLimit=320
                ),
            ),
            # Stack the parts in the order the legend lists them rather than
            # alphabetically, so the bars and the legend read the same way down.
            order=alt.Order("part_order:Q"),
            tooltip=[
                alt.Tooltip("setting:N", title=dial.label),
                alt.Tooltip("part:N", title="Cost of"),
                alt.Tooltip("cost:Q", title="Cost per unit of demand", format=".4f"),
            ],
        )
        .properties(
            width="container",
            height=300,
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=11, titleFontSize=11.5)
        .configure_legend(labelFontSize=11, titleFontSize=11)
    )
    return cast(alt.Chart, chart)


def matched_fill_chart(frame: pl.DataFrame, recommended: str) -> alt.LayerChart:
    """The project's cleanest comparison: waste at the same service to the shopper.

    Four lines of equal weight make a reader hunt for the point. The recommended rule
    is drawn heavier and the other three are held back, so the comparison reads in the
    order it matters without hiding anything.
    """
    labels = frame.select("policy", "label").unique(maintain_order=True).to_dicts()
    domain = [row["label"] for row in labels]
    colours = [POLICY_COLOURS[row["policy"]] for row in labels]
    tooltip = [
        alt.Tooltip("label:N", title="Ordering rule"),
        alt.Tooltip("fill_rate:Q", title="Demand met", format=".1%"),
        alt.Tooltip("waste_rate:Q", title="Thrown away", format=".2%"),
    ]

    def encodings(legend: bool) -> dict[str, Any]:
        return {
            "x": alt.X(
                "fill_rate:Q",
                axis=_axis_x(
                    "Share of demand met (the shopper's experience)", format=".1%", tickCount=5
                ),
                scale=alt.Scale(domain=[0.945, 0.995], nice=False),
            ),
            "y": alt.Y(
                "waste_rate:Q",
                axis=_axis_y("Share of deliveries thrown away at expiry", format=".0%"),
                scale=alt.Scale(domain=[0.0, 0.16]),
            ),
            "color": alt.Color(
                "label:N",
                scale=alt.Scale(domain=domain, range=colours),
                legend=alt.Legend(
                    title="Ordering rule", orient="bottom", columns=2, labelLimit=320
                )
                if legend
                else None,
            ),
        }

    rest = alt.Chart(frame.filter(pl.col("policy") != recommended))
    best = alt.Chart(frame.filter(pl.col("policy") == recommended))
    layers = [
        rest.mark_line(strokeWidth=2, opacity=0.6).encode(**encodings(True)),
        rest.mark_point(filled=True, size=55, opacity=0.7).encode(
            **encodings(True), tooltip=tooltip
        ),
        best.mark_line(strokeWidth=4).encode(**encodings(False)),
        best.mark_point(filled=True, size=110).encode(**encodings(False), tooltip=tooltip),
    ]
    chart = (
        alt.layer(*layers)
        .properties(
            width="container",
            height=320,
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=11, titleFontSize=11.5)
        .configure_legend(labelFontSize=11, titleFontSize=11)
    )
    return cast(alt.LayerChart, chart)


def layer_chart(rows: list[Layer]) -> alt.LayerChart:
    """What each thing we tuned was worth, so the reader can see where the money was."""
    frame = pl.DataFrame(
        {
            "layer": [row.label.capitalize() for row in rows],
            "saving": [row.saving for row in rows],
            "trials": [row.trials for row in rows],
            "against": [row.measured_against for row in rows],
            "order": [row.step for row in rows],
        }
    )
    base = alt.Chart(frame)
    encodings: dict[str, Any] = {
        "y": alt.Y(
            "layer:N",
            sort=alt.SortField("order"),
            axis=alt.Axis(title=None, labelColor=charts.INK, labelFontSize=11.5, labelLimit=240),
        ),
        "x": alt.X(
            "saving:Q",
            axis=_axis_x("Share of the cost it took out", format=".0%", tickCount=5),
            scale=alt.Scale(domain=[0.0, 0.5]),
        ),
    }
    bars = base.mark_bar(color=charts.ACCENT, cornerRadiusEnd=4, height=28).encode(
        **encodings,
        tooltip=[
            alt.Tooltip("layer:N", title="Tuned"),
            alt.Tooltip("saving:Q", title="Cost taken out", format=".1%"),
            alt.Tooltip("trials:Q", title="Trials per rule"),
            alt.Tooltip("against:N", title="Measured against"),
        ],
    )
    text = base.mark_text(
        align="left", dx=7, color=charts.INK, fontSize=11.5, fontWeight=600
    ).encode(y=encodings["y"], x=encodings["x"], text=alt.Text("saving:Q", format=".1%"))
    chart = (
        alt.layer(bars, text)
        .properties(
            width="container",
            height=170,
        )
        .configure_view(stroke=None)
        .configure_axis(labelFontSize=11, titleFontSize=11.5)
    )
    return cast(alt.LayerChart, chart)


# ── The page ───────────────────────────────────────────────────────────────


def _banner() -> None:
    _html(
        f'<div class="hero"><div class="hero-title">{PAGE_TITLE}</div>'
        f'<div class="hero-subtitle">{SUBTITLE}</div>'
        '<div class="hero-phase">Demand recovery · Quantile forecasts · Reorder engine '
        "· Shelf simulator · Tuning</div>"
        '<div class="hero-by">'
        f'<span class="by">Built by {AUTHOR_NAME}</span>'
        f'<a href="{AUTHOR_GITHUB}" target="_blank" rel="noopener">'
        '<span class="logo icon-github"></span>GitHub</a>'
        f'<a href="{AUTHOR_LINKEDIN}" target="_blank" rel="noopener">'
        '<span class="logo icon-linkedin"></span>LinkedIn</a>'
        "</div></div>"
    )


def _headline_block(head: Headline, scope: dict[str, Any]) -> None:
    """One sentence a reader can repeat, and one line saying what it was measured on.

    The before-and-after figures live on the cards underneath rather than in here. A
    headline that carries every number is a paragraph, and a paragraph is skipped.
    """
    _html(
        '<div class="headline">'
        f'<div class="headline-main">Fitting one ordering setting on three earlier weeks took '
        f"{as_percent(head.saving)} off the cost of running the shelf on a week the fitting "
        "never saw.</div>"
        f'<div class="headline-support">Measured across {as_count(scope["series"])} '
        f"store-products over {scope['days']} days "
        f"({scope['first_day']} to {scope['last_day']}). Cost is a ratio, not money: the "
        "dataset carries no prices.</div></div>"
    )


def _kpi_row(head: Headline, scope: dict[str, Any]) -> None:
    columns = st.columns(4, gap="small")
    # The fill rate moved down, not up: the fitted setting buys the saving by holding
    # slightly fewer units. Saying so on the card is the honest reading, and it is the
    # trade-off the whole page is about.
    fill_fell = head.fill_rate < head.fill_rate_before
    cards = [
        _kpi(
            "cost",
            "Cost of running the shelf",
            as_cost(head.cost_after),
            "per unit of demand",
            "Lost sales, write-offs and overnight stock, added up as ratios.",
            delta=f"{DOWN} {as_percent(head.saving)} from {as_cost(head.cost_before)}",
            tone="good",
            feature=True,
        ),
        _kpi(
            "fill",
            "Demand met",
            as_percent(head.fill_rate, 2),
            "of what shoppers wanted",
            "Counted against recovered demand, so demand hidden by an empty shelf "
            "still counts as missed.",
            delta=f"{DOWN if fill_fell else UP} from "
            f"{as_percent(head.fill_rate_before, 2)} before fitting",
            tone="flat",
        ),
        _kpi(
            "waste",
            "Thrown away",
            as_percent(head.waste_rate, 2),
            "of deliveries",
            "Stock that reached its expiry date on the shelf before anyone bought it.",
            delta=f"{DOWN} from {as_percent(head.waste_rate_before, 2)} before fitting",
            tone="good",
        ),
        _kpi(
            "scope",
            "Priced on a held-out week",
            as_count(scope["series"]),
            "store-products",
            f"{as_count(scope['total_demand_units'])} units of demand, read once after the "
            "settings were fixed.",
            delta=f"{scope['days']} days, held out",
            tone="flat",
        ),
    ]
    for column, card in zip(columns, cards, strict=True):
        with column:
            _html(card)


def _dial_section(bundle: dict[str, Any]) -> None:
    head: Headline = bundle["headline"]
    policies: list[PolicyRow] = bundle["policies"]
    scope = bundle["scope"]
    _section(
        "Turn the dial yourself",
        "One setting decides how full the shelves are. Move it and the week is priced "
        "again from the simulation that has already been run at each of these settings. "
        "The dashboard never guesses a value between two of them.",
    )
    by_policy = {row.policy: row for row in policies}
    labels = {row.label: row.policy for row in policies}
    left, right = st.columns([1, 1], gap="medium")
    with left:
        chosen_label = st.selectbox(
            "Ordering rule",
            list(labels),
            index=list(labels).index(head.label),
            help="Four ways to decide tomorrow's order, all priced on the same week "
            "and the same demand.",
        )
    policy = labels[chosen_label]
    row = by_policy[policy]
    points: list[DialPoint] = bundle["dials"][policy]
    dial = row.dial
    cheapest = data.cheapest_point(points)
    settings = [point.setting for point in points]
    with right:
        setting = st.select_slider(
            f"{dial.label} ({dial.unit})",
            options=settings,
            value=cheapest.setting,
            format_func=lambda value: as_setting(float(value), dial),
            help=dial.help_text,
        )
    point = next(item for item in points if item.setting == setting)
    shipped = data.shipped_point(policy, points)

    readouts = st.columns(3, gap="small")
    cost_delta = point.cost_per_unit_demand - cheapest.cost_per_unit_demand
    tone = "flat" if abs(cost_delta) < 1e-9 else ("bad" if cost_delta > 0 else "good")
    cost_note = (
        "the cheapest setting on this week"
        if abs(cost_delta) < 1e-9
        else f"{as_cost(abs(cost_delta))} {'above' if cost_delta > 0 else 'below'} "
        "the cheapest setting on this week"
    )
    with readouts[0]:
        _html(
            _readout(
                "Cost per unit of demand",
                as_cost(point.cost_per_unit_demand),
                cost_note,
                tone,
            )
        )
    with readouts[1]:
        _html(
            _readout(
                "Demand met",
                as_percent(point.fill_rate, 2),
                f"{as_count(point.demand_units - point.lost_units)} of "
                f"{as_count(point.demand_units)} units sold",
                "flat",
            )
        )
    with readouts[2]:
        _html(
            _readout(
                "Thrown away",
                as_percent(point.waste_rate, 2),
                f"{as_count(point.wasted_units)} units past their {scope['shelf_life_days']}-day "
                "shelf life",
                "flat",
            )
        )
    st.write("")
    split = data.cost_split(point)
    biggest = max(split, key=lambda key: split[key])
    biggest_label = dict(COST_PARTS)[biggest]
    note = (
        f"The dial was fitted to {as_setting(row.setting, dial)} on three earlier weeks "
        f"and costs {as_cost(row.cost_after)} here, against {as_cost(row.cost_before)} at the "
        "setting this rule shipped with."
    )
    if shipped is None:
        note += (
            " That earlier setting is worked out per product by the newsvendor formula, "
            "so it is not a single point on this dial."
        )
    if dial.name == "service_level" and setting < scope["trusted_quantile_floor"]:
        note += (
            f" Settings below {scope['trusted_quantile_floor']:.2f} read a part of the "
            "forecast range this project measured as poorly calibrated, so a cost from "
            "there is reported but not relied on."
        )
    _chart_card(
        "chart_dial",
        f"Cost is lowest at {as_setting(cheapest.setting, dial)} and climbs on both sides",
        f"{row.label}, priced over the held-out week at every setting the simulation has "
        "already been run at. Running out costs more than throwing away, so the bottom of "
        "the curve is not in the middle.",
        dial_chart(points, point, dial, row.setting, row.cost_after, shipped),
        note,
        f"Line chart of cost per unit of demand against {dial.label.lower()} for "
        f"{row.label}, lowest at {as_setting(cheapest.setting, dial)}.",
    )
    _chart_card(
        "chart_cost_split",
        "Ordering more trades empty shelves for write-offs and overnight stock",
        f"{row.label}. The same held-out week at every setting of the dial, split into the "
        "three things the simulator charges for.",
        cost_split_chart(points, dial),
        "Turning the dial up fills shelves, and the saving on lost sales stops covering the "
        f"write-offs and the stock sitting overnight. At {as_setting(point.setting, dial)} the "
        f"largest single cost is {biggest_label.lower()}, at {as_cost(split[biggest])} per unit "
        "of demand.",
        "Stacked bar chart splitting the cost at each dial setting into lost demand, stock "
        "thrown away and stock held overnight.",
    )


def _action_block(bundle: dict[str, Any]) -> None:
    head: Headline = bundle["headline"]
    model = bundle["model"]
    pack = bundle["pack"]
    _section(
        "What to do with this",
        "The recommendation a planner could act on tomorrow, and the two things that "
        "look like recommendations and are not.",
    )
    _html(
        '<div class="action"><div class="action-title">Recommended action</div>'
        f'<div class="action-main">Order to the average forecast '
        f"{as_cover_phrase(head.setting, head.dial)}. Spend the next effort on the ordering "
        "settings rather than on the model.</div>"
        f'<div class="action-body">Fitted on three earlier weeks. On the held-out week it met '
        f"{as_percent(head.fill_rate, 2)} of demand and threw away "
        f"{as_percent(head.waste_rate, 2)} of deliveries, at {as_cost(head.cost_after)} per unit "
        f"of demand against {as_cost(head.cost_before)} before.<br>"
        "The rule that wins is the plain one: it adds up the middle forecast, takes a fraction "
        "of a day off, and never reads a percentile of the forecast at all. Retuning the model "
        f"itself was worth {as_percent(model['saving'])} on top \u2014 kept, and a small "
        "fraction of what the ordering setting was worth.</div></div>"
    )
    left, right = st.columns(2, gap="medium")
    with left:
        _html(
            '<div class="note-card"><h4>Reported, not adopted: the pack size</h4>'
            f"<p>Buying in packs of {pack['case_pack']:.3f} of a unit rather than "
            f"{bundle['scope']['case_pack']:.1f} was worth another "
            f"{as_percent(pack['saving'])}. It is not applied, because changing a pack size "
            "is a purchasing negotiation rather than a setting this system can turn. The "
            "ranking of the four rules is the same at both pack sizes, which was checked "
            "rather than assumed.</p></div>"
        )
    with right:
        floor = bundle["floor"]
        _html(
            '<div class="note-card"><h4>Measured, not relied on: the cheapest percentile</h4>'
            f"<p>The two newsvendor rules are cheapest at a percentile of "
            f"{floor['unconstrained_setting']:.3f}, below the {floor['floor']:.2f} mark where "
            "this project's own checks found the forecast's lower range poorly calibrated. "
            f"Held at the mark they cost {as_cost(floor['constrained_cost'])}, against "
            f"{as_cost(floor['unconstrained_cost'])} below it. The recommended rule sidesteps "
            "the question: it reads no percentile.</p></div>"
        )


def _hero_chart(bundle: dict[str, Any]) -> None:
    """The single clearest picture of the result, directly under the cards.

    It needs no control to make its point, which is why it comes before the dial: a
    reader who moves nothing has still seen the finding.
    """
    head: Headline = bundle["headline"]
    scope = bundle["scope"]
    frame: pl.DataFrame = bundle["matched_fill"]
    _section(
        "The result in one picture",
        f"Every rule ordering for the same {as_count(scope['series'])} store-products, over "
        "the same days, against the same demand. The only difference between them is how "
        "much they ordered.",
    )
    at_97 = {
        row["policy"]: row["waste_rate"]
        for row in frame.filter(pl.col("fill_rate") == 0.97).iter_rows(named=True)
    }
    rule_of_thumb = at_97["last_week"]
    ours = at_97[head.policy]
    _chart_card(
        "chart_matched_fill",
        "At the same service to the shopper, forecasting throws away far less",
        "Each rule walked across its own dial until it met the same share of demand. "
        "Down and to the right is better. The heavy line is the recommended rule.",
        matched_fill_chart(frame, head.policy),
        "Hold every rule to meeting 97% of demand and ordering last week's sales throws away "
        f"{as_percent(rule_of_thumb, 1)} of what it receives, against "
        f"{as_percent(ours, 2)} for the recommended rule: the same shoppers served for "
        f"about {_fraction(ours, rule_of_thumb)} of the waste. A line stops where that "
        "rule cannot reach a higher fill rate at any setting.",
        "Line chart of waste against the share of demand met for four ordering rules; the "
        "rule-of-thumb line sits well above the three forecast lines.",
    )


def _supporting(bundle: dict[str, Any]) -> None:
    _section(
        "Where the saving actually came from",
        "Three things were searched against simulated cost on the same three earlier weeks. "
        "Only one of them mattered.",
    )
    layers: list[Layer] = bundle["layers"]
    model = bundle["model"]
    trials = ", ".join(f"{row.trials} trials for {row.label}" for row in layers)
    # The ratio in the title is read off the two layers rather than written down, so a
    # rerun that changes either of them cannot leave the heading claiming the old gap.
    biggest = max(layers, key=lambda row: row.saving)
    times = round(biggest.saving / model["saving"]) if model["saving"] > 0 else 0
    _chart_card(
        "chart_layers",
        f"The {biggest.label} was worth about {times} times what the model was",
        "Each layer was searched against simulated cost on three earlier weeks. The first "
        "two stack on each other; the model row is the same comparison run on its own.",
        layer_chart(layers),
        "Searched with Optuna against simulated cost and tracked run by run in MLflow: "
        f"{trials}. The expensive layer is the model, and it is the one that bought the "
        "least, which is a result worth reporting rather than hiding.",
        "Bar chart of the share of cost each tuning layer removed: the service level is far "
        "the largest bar.",
    )


def _policy_table(policies: list[PolicyRow]) -> None:
    head = (
        "<table class='grid'><tr><th style='width:30%'>Ordering rule</th>"
        "<th style='width:17%'>Setting fitted</th><th>Cost before</th><th>Cost after</th>"
        "<th>Demand met</th><th>Thrown away</th></tr>"
    )
    best = min(policies, key=lambda row: row.cost_after)
    body = "".join(
        f'<tr class="{"best" if row.policy == best.policy else ""}">'
        f"<td>{row.label}</td>"
        f"<td class='num'>{as_setting(row.setting, row.dial)}</td>"
        f"<td class='num'>{as_cost(row.cost_before)}</td>"
        f"<td class='num'>{as_cost(row.cost_after)}</td>"
        f"<td class='num'>{as_percent(row.fill_rate, 2)}</td>"
        f"<td class='num'>{as_percent(row.waste_rate, 2)}</td></tr>"
        for row in policies
    )
    _html(head + body + "</table>")


def _details(bundle: dict[str, Any]) -> None:
    head: Headline = bundle["headline"]
    scope = bundle["scope"]
    model = bundle["model"]
    _section(
        "If you want the detail",
        "Everything below is optional. The page above is the result.",
    )
    with st.expander("All four ordering rules, before and after their setting was fitted"):
        _policy_table(bundle["policies"])
        _html(
            '<div class="chart-note">Fitted on '
            f"{len(head.tuned_on)} earlier weeks, scored on the held-out week. Fitting helped "
            "every rule, and the rule that was cheapest on the earlier weeks is the one that "
            "was cheapest here too.</div>"
        )
    with st.expander("How this was tested, and what was read only once"):
        _html(
            f"<p>The settings were fitted on {len(head.tuned_on)} rolling-origin weeks inside "
            "the training data. The evaluation week was then opened once, after the settings "
            "were written down, and nothing was refitted after seeing it. That order is "
            "enforced in code rather than remembered: the step that scores the evaluation week "
            "reads its settings out of the tuning record and refuses to run if no tuning run "
            "has written them.</p>"
            f"<p>The week is {scope['days']} days of {as_count(scope['series'])} store-products, "
            f"{as_count(scope['total_demand_units'])} units of demand, on a shelf with a "
            f"{scope['shelf_life_days']}-day life and a {scope['lead_time_days']}-day lead time. "
            "Demand is the recovered demand, not recorded sales, so a rule is not rewarded for "
            "causing the empty shelf it is then graded on.</p>",
        )
    with st.expander("Method details"):
        ratios = data.cost_ratios()
        ratio_text = "".join(
            f"<tr><td>{name}</td><td class='num'>{value:.2f}</td></tr>"
            for name, value in ratios.items()
        )
        _html(
            "<p><b>The pipeline.</b> Hourly sales and stock-status flags become a daily table; "
            "the demand hidden by hours with an empty shelf is recovered from each product's "
            "own intraday shape; a single LightGBM model is fitted at five percentiles with "
            "conformal calibration; the forecast becomes an order through a newsvendor rule "
            "with shelf life, lead time and pack size; and every rule is priced through a "
            "day-by-day shelf simulator.</p>"
            "<p><b>The cost ratios.</b> The dataset carries no prices, so costs are ratios and "
            "are assumptions rather than measurements. Anchored on one unit of lost demand:</p>"
            f"<table class='grid'><tr><th>Cost of</th><th>Relative to a lost sale</th></tr>"
            f"{ratio_text}</table>"
            "<p style='margin-top:10px'><b>The model layer.</b> "
            f"{model['trials']} trials, each refitting five percentile models on each of the "
            f"three weeks. Simulated cost went from {as_cost(model['shipped_cost'], 5)} to "
            f"{as_cost(model['cost_per_unit_demand'], 5)} and pinball loss from "
            f"{model['shipped_pinball']:.4f} to {model['pinball_mean']:.4f}; the two measures "
            "ranked all eight trials identically. Every parameter moved towards a smaller, more "
            "cautious model rather than a bigger one.</p>"
        )
    with st.expander("What this does not establish"):
        floor = bundle["floor"]
        _html(
            "<p>One setting for all 50,000 store-products. A setting per category is the "
            "obvious next step and is not tried here; the dataset's category ids are encoded "
            "integers with no published names, so such a setting could be fitted but not "
            "explained to a buyer.</p>"
            "<p>One week of one dataset, five days from a single forecast, and recovered "
            "demand standing in for the truth at a measured 26.8% error. The three fitting "
            "weeks disagree with each other by more than the rules disagree with each other, "
            "so the ranking is reported because it held in all three, while the absolute level "
            "belongs to these weeks.</p>"
            f"<p>The fitted setting is fitted to the cost ratios above. Change what a stockout "
            "costs relative to a write-off and the right setting moves, which is exactly why "
            "this page lets you move it. A number tuned against an assumption is not a "
            "measurement.</p>"
            f"<p>{model['trials']} trials is not a hyperparameter search. It is enough to say "
            "that model capacity is not what is holding this system back, and not enough to say "
            "no configuration would do better. And the cheapest percentile for the newsvendor "
            f"rules, {floor['unconstrained_setting']:.3f}, sits below the "
            f"{floor['floor']:.2f} calibration mark, so it is reported as an extrapolation "
            "rather than used.</p>"
        )


def _footer() -> None:
    _html("<hr style='border:none;height:1px;background:#dbe3e8;margin:30px 0 0 0;'>")
    _html(
        '<div class="footer">'
        f'<div class="footer-name">{PAGE_TITLE}</div>'
        f'<div class="footer-author">Built by {AUTHOR_NAME}</div>'
        f'<div class="footer-meta">Data source: <a href="{DATA_SOURCE_URL}" target="_blank" '
        f'style="color:#475569">{DATA_SOURCE}</a>. Costs are ratios, not currency.</div>'
        '<div class="footer-links">'
        f'<a href="{AUTHOR_GITHUB}" target="_blank"><span class="logo icon-github"></span>'
        "GitHub</a>"
        f'<a href="{AUTHOR_LINKEDIN}" target="_blank"><span class="logo icon-linkedin"></span>'
        "LinkedIn</a>"
        "</div></div>"
    )


def main(root: Path = DEFAULT_TABLES) -> None:
    st.set_page_config(page_title="Fresh Demand and Reorder", layout="wide")
    _html(CUSTOM_CSS)
    _banner()
    absent = data.missing_artifacts(root)
    if absent:
        st.error(
            "The result tables this dashboard reads are not in `reports/tables`: "
            + ", ".join(absent)
            + ". Run `make all`, or `fresh simulate --split eval && fresh tune --confirm`, "
            "to write them."
        )
        return
    bundle = _load(str(root), _fingerprint(root))
    _headline_block(bundle["headline"], bundle["scope"])
    _kpi_row(bundle["headline"], bundle["scope"])
    _hero_chart(bundle)
    _action_block(bundle)
    _dial_section(bundle)
    _supporting(bundle)
    _details(bundle)
    _footer()


if __name__ == "__main__":  # pragma: no cover - Streamlit runs this file directly
    main()
