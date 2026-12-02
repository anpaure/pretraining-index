"""Official v2 scoring of saved ten-answer responses."""
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

BANK = Path(__file__).resolve().parents[1] / "runs" / "anpi_v2_cloze_500.json"


@lru_cache(maxsize=1)
def scoring_bank():
    docs = json.loads(BANK.read_text(encoding="utf-8"))["docs"]
    bank = {}
    for doc in docs:
        retained = []
        for i, answer in enumerate(doc["answers"]):
            if doc["domain"] == "code" and re.search(
                r"\b" + re.escape(answer) + r"\b", doc["masked_text"], re.IGNORECASE
            ):
                continue
            retained.append((i, answer))
        bank[doc["doc_id"]] = (doc["domain"], doc["url"], retained)
    return bank


@dataclass(frozen=True)
class Score:
    domain: str
    url: str
    blanks: int
    hits: int
    case_sensitive_hits: int


def score_rows(rows):
    bank = scoring_bank()
    scores = {}
    for row in rows:
        if not row.get("ok"):
            continue
        key = row["doc_id"]
        domain, url, retained = bank[key]
        preds = row["preds"]
        if len(preds) != 10 or key in scores or row["domain"] != domain:
            raise ValueError(f"Invalid cloze trace for {key}")
        scores[key] = Score(domain, url, len(retained),
                            sum(preds[i].lower() == answer.lower() for i, answer in retained),
                            sum(preds[i] == answer for i, answer in retained))
    return scores


def domain_rates(scores, case_sensitive=False):
    hits, blanks = defaultdict(int), defaultdict(int)
    for row in scores:
        hits[row.domain] += row.case_sensitive_hits if case_sensitive else row.hits
        blanks[row.domain] += row.blanks
    return {domain: hits[domain] / n for domain, n in blanks.items() if n}


def mean_accuracy(rows):
    rates = domain_rates(score_rows(rows).values())
    return sum(rates.values()) / len(rates) if rates else 0.0


def clustered_se(scores):
    """Linearized SE of the equal-domain mean, clustering document residuals by source URL."""
    rates = domain_rates(scores)
    denominators = defaultdict(int)
    for row in scores:
        denominators[row.domain] += row.blanks
    residuals = defaultdict(lambda: defaultdict(float))
    for row in scores:
        residuals[row.domain][row.url] += row.hits - rates[row.domain] * row.blanks
    variance = 0.0
    for domain, clusters in residuals.items():
        n = len(clusters)
        if n > 1:
            variance += n / (n - 1) * sum(x*x for x in clusters.values()) / denominators[domain]**2
    return math.sqrt(variance) / len(rates)
