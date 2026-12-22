"""Shared look & feel for the dashboard: CSS and small HTML component helpers."""
from __future__ import annotations

import html

import streamlit as st

CSS = """
<style>
html, body, [class*="css"] { font-family: "Inter", "Segoe UI", system-ui, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1250px; }
h1, h2, h3 { letter-spacing: -0.01em; }
.hero {
  padding: 1.6rem 1.8rem; border-radius: 18px; margin-bottom: 1.2rem;
  background: linear-gradient(135deg, #1B2250 0%, #2A1B54 55%, #0F3A4A 100%);
  border: 1px solid #2E3A6B;
}
.hero h1 { margin: 0 0 .35rem 0; font-size: 2rem; }
.hero p { margin: 0; color: #CBD5E1; font-size: 1.02rem; line-height: 1.5; }
.card {
  background: #131A2E; border: 1px solid #25304F; border-radius: 14px;
  padding: 1rem 1.15rem; height: 100%;
}
.card .label { color: #94A3B8; font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; }
.card .value { font-size: 1.75rem; font-weight: 700; color: #F1F5F9; line-height: 1.25; }
.card .caption { color: #94A3B8; font-size: .82rem; margin-top: .15rem; }
.callout { border-left: 4px solid #8B5CF6; background: #151D36; padding: .8rem 1rem;
           border-radius: 8px; margin: .6rem 0; color: #CBD5E1; font-size: .93rem; }
.callout.warn { border-color: #FBBF24; }
.callout.good { border-color: #34D399; }
.result-card { text-align:center; padding: 1.4rem 1rem; border-radius: 16px;
  background: linear-gradient(135deg, #1B2250, #26124A); border: 1px solid #3B4A85; }
.result-card .rating { font-size: 3rem; font-weight: 800; color: #A78BFA; }
.result-card .sub { color: #CBD5E1; }
.pill { display:inline-block; padding: .1rem .6rem; border-radius: 999px; font-size: .75rem;
        background:#25304F; color:#CBD5E1; margin-right:.3rem; }
section[data-testid="stSidebar"] { border-right: 1px solid #1E2745; }
@media (max-width: 700px) { .hero h1 { font-size: 1.5rem; } .card .value { font-size: 1.35rem; } }
</style>
"""


def inject_css() -> None:
    """Add the dashboard CSS to the page."""
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    """Large gradient banner at the top of a page."""
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>',
                unsafe_allow_html=True)


def metric_card(label: str, value: object, caption: str = "") -> None:
    """A single KPI card. All text is HTML-escaped."""
    st.markdown(
        f'<div class="card"><div class="label">{html.escape(str(label))}</div>'
        f'<div class="value">{html.escape(str(value))}</div>'
        f'<div class="caption">{html.escape(str(caption))}</div></div>',
        unsafe_allow_html=True,
    )


def callout(text: str, kind: str = "info") -> None:
    """Highlighted note. kind: info | warn | good."""
    css = {"warn": "callout warn", "good": "callout good"}.get(kind, "callout")
    st.markdown(f'<div class="{css}">{html.escape(text)}</div>', unsafe_allow_html=True)


def missing_artifacts_message(what: str, command: str) -> None:
    """Friendly message shown when a required file has not been generated yet."""
    st.warning(f"{what} not found. Generate it by running this in your terminal:")
    st.code(command, language="powershell")
