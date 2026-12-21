"""Backend: pull revenue and EPS figures out of a financial news article.

Same chain as 05-gen-ai-and-agentic-ai/3_output_parser.ipynb:
prompt -> Groq LLM -> JSON output parser.
"""

import re

from dotenv import load_dotenv
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

MODEL = "openai/gpt-oss-20b"

KEYS = ("revenue_actual", "revenue_expected", "eps_actual", "eps_expected")

PROMPT = """
From the below news article, extract revenue and eps in JSON format containing the
following keys: 'revenue_actual', 'revenue_expected', 'eps_actual', 'eps_expected'.

Each value should have a unit such as million or billion.

Only return the valid JSON. No preamble.

Article
=======
{article}
"""

_MULTIPLIERS = {
    "trillion": 1e12, "t": 1e12,
    "billion": 1e9, "b": 1e9,
    "million": 1e6, "m": 1e6,
    "thousand": 1e3, "k": 1e3,
}


def build_chain():
    """Create the extraction chain. Needs GROQ_API_KEY in the environment."""
    llm = ChatGroq(model_name=MODEL, temperature=0, reasoning_effort="low")
    return PromptTemplate.from_template(PROMPT) | llm | JsonOutputParser()


def extract(chain, article: str) -> dict:
    """Run the chain and return a dict with the four expected keys."""
    result = chain.invoke({"article": article})
    return {key: result.get(key) for key in KEYS}


def to_number(value) -> float | None:
    """Turn a value such as '$25.18 billion' or '72 cents' into a plain float."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).lower().replace(",", "")
    match = re.search(r"(\d+(?:\.\d+)?)\s*(trillion|billion|million|thousand|[tbmk])?\b", text)
    if not match:
        return None
    number = float(match.group(1))
    if match.group(2):
        number *= _MULTIPLIERS[match.group(2)]
    if "cent" in text:
        number /= 100
    return number


def compare(actual, expected) -> dict | None:
    """Return the surprise (in percent) and a beat / miss / in line verdict."""
    a, e = to_number(actual), to_number(expected)
    if a is None or e is None or e == 0:
        return None
    pct = (a - e) / e * 100
    verdict = "Beat" if pct > 0.005 else "Miss" if pct < -0.005 else "In line"
    return {"pct": pct, "verdict": verdict}
