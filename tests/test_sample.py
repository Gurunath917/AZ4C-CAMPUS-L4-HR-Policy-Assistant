"""Sample tests: they fail until you write assistant/qa.py. They ask the questions in data/sample_qa.json (made by
data/generate.py from YOUR handbook). Add your own tests next to these, and build your own set of 20+ questions for
RESEARCH.md: we read them."""
import json
import re
from pathlib import Path

import pytest

from assistant import answer

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_qa.json"
if not SAMPLES.exists():
    pytest.exit("run  python data/generate.py --me <your email>  first", returncode=1)


def simple(text: str) -> str:
    """'₹1,500' -> '1500', lower case, single spaces."""
    return " ".join(re.sub(r"(?<=\d),(?=\d)", "", str(text).lower().replace("₹", " ")).split())


@pytest.mark.parametrize("item", json.loads(SAMPLES.read_text(encoding="utf-8")), ids=lambda x: x["question"][:40])
def test_sample_question(item):
    got = answer(item["question"])
    assert set(got) == {"answer", "section"}
    if item["section"] is None:
        assert got["section"] is None and "ask hr" in simple(got["answer"])
        return
    number = re.search(r"\b([A-Z]\.\d+|\d+\.\d+)\b", str(got["section"] or ""))
    assert number and number.group(1) == item["section"], f"section {got['section']!r}, want {item['section']}"
    for fact in item["must_include"]:
        assert re.search(rf"\b{re.escape(fact)}\b", simple(got["answer"])), f"{fact!r} not in {got['answer']!r}"
