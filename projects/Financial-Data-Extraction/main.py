import json
import os

import pandas as pd
import streamlit as st
from langchain_core.exceptions import OutputParserException

from extractor import KEYS, build_chain, compare, extract

st.set_page_config(page_title="Financial data extraction", page_icon=":material/finance:")

SAMPLES = {
    "Company A": """
Here's what the company reported compared with what Wall Street was expecting, based on a survey of analysts by LSEG:

Earnings per share: 72 cents, adjusted vs. 58 cents expected
Revenue: $25.18 billion vs. $25.37 billion expected
""".strip(),
    "iPhone maker": """
Here's how the iPhone maker did versus LSEG consensus estimates for the quarter ending Sept. 28:

Earnings per share: $1.64, adjusted, versus $1.60 estimated
Revenue: $94.93 billion vs. $94.58 billion estimated
""".strip(),
}


@st.cache_resource
def get_chain():
    return build_chain()


@st.cache_data(ttl="1h", max_entries=50, show_spinner=False)
def run_extraction(article: str) -> dict:
    return extract(get_chain(), article)


def load_sample():
    choice = st.session_state.sample
    if choice:
        st.session_state.article = SAMPLES[choice]


st.title("Financial data extraction")
st.caption(
    "Paste an earnings news article. The app extracts revenue and earnings per share "
    "(actual vs. expected) and shows whether the company beat or missed."
)

if not os.environ.get("GROQ_API_KEY"):
    st.error(
        "GROQ_API_KEY is not set. Add it to a .env file next to the repo root and restart the app.",
        icon=":material/key_off:",
    )
    st.stop()

st.session_state.setdefault("article", SAMPLES["Company A"])
st.session_state.setdefault("result", None)

st.segmented_control(
    "Try a sample article",
    list(SAMPLES),
    key="sample",
    on_change=load_sample,
)

with st.form("extract_form", border=False):
    st.text_area("News article", key="article", height=200)
    submitted = st.form_submit_button("Extract data", type="primary", icon=":material/search:")

if submitted:
    article = st.session_state.article.strip()
    if not article:
        st.warning("Paste an article first.", icon=":material/edit_note:")
        st.session_state.result = None
    else:
        try:
            with st.spinner("Extracting figures..."):
                st.session_state.result = run_extraction(article)
        except OutputParserException:
            st.session_state.result = None
            st.error(
                "The model did not return valid JSON. Try again or shorten the article.",
                icon=":material/error:",
            )
        except Exception as exc:  # network, auth, rate limit
            st.session_state.result = None
            st.error(f"Extraction failed: {exc}", icon=":material/error:")

result = st.session_state.result
if result:
    st.subheader("Results")

    cards = [
        ("Revenue", result["revenue_actual"], result["revenue_expected"]),
        ("Earnings per share", result["eps_actual"], result["eps_expected"]),
    ]
    cols = st.columns(2)
    for col, (label, actual, expected) in zip(cols, cards):
        outcome = compare(actual, expected)
        with col, st.container(border=True):
            st.metric(
                label,
                str(actual) if actual is not None else "Not found",
                delta=f"{outcome['pct']:+.2f}% vs. expected" if outcome else None,
                delta_color="off",
                border=False,
            )
            st.caption(f"Expected: {expected if expected is not None else 'Not found'}")
            if outcome:
                icon = {
                    "Beat": ":material/trending_up:",
                    "Miss": ":material/trending_down:",
                    "In line": ":material/trending_flat:",
                }[outcome["verdict"]]
                st.badge(outcome["verdict"], icon=icon)

    table = pd.DataFrame(
        {
            "Metric": ["Revenue", "Earnings per share"],
            "Actual": [result["revenue_actual"], result["eps_actual"]],
            "Expected": [result["revenue_expected"], result["eps_expected"]],
        }
    ).astype(str)
    st.dataframe(
        table,
        hide_index=True,
        alt="Actual and expected revenue and earnings per share extracted from the article",
    )

    with st.expander("Raw JSON"):
        st.code(json.dumps({k: result[k] for k in KEYS}, indent=2), language="json")

    st.download_button(
        "Download JSON",
        json.dumps(result, indent=2),
        file_name="financial_data.json",
        mime="application/json",
        icon=":material/download:",
    )
