"""Score the frozen ANPI continuation bank through SubQ's choice-only Decisions API."""
import concurrent.futures
import getpass
import json
import os
from pathlib import Path
import random
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "runs/anpaure_v1_n1000.json"
OUT = ROOT / "runs/subq_decisions"
MODEL = "subq-snap-1.2"
# The retired ID is a routing control. SubQ documents that it now serves Snap 1.2.
MODELS = (MODEL, "subq-snap-1.1")
LETTERS = "ABCDEFGH"


def decide(model, item, key):
    criteria = dict(zip(LETTERS, item["candidates"], strict=True))
    payload = {
        "model": model,
        "state": item["prefix_text"][-900:],
        "questions": {"next": {"type": "choice", "instructions":
            f"Which is the authentic next text in this {item['domain']} document?",
            "criteria": criteria}},
    }
    req = urllib.request.Request("https://api.subq.ai/v1/systemone",
        data=json.dumps(payload).encode(), headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=70) as response:
                data = json.load(response)
            answer = data["answers"]["next"]
            if data["model"] != model or answer["choice"] not in criteria:
                raise ValueError("Unexpected model ID or choice")
            return {"item_id": item["item_id"], "model": model, "choice": answer["choice"],
                    "gold": LETTERS[item["gold_idx"]], "domain": item["domain"], "usage": data["usage"]}
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504, 529} or attempt == 7:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == 7:
                raise
        time.sleep(min(60, 2**attempt) + random.random())


def score_snapshot():
    gold = {it["item_id"]: LETTERS[it["gold_idx"]] for it in json.loads(BANK.read_text())["items"]}
    rows = [json.loads(line) for line in (OUT / f"{MODEL}.jsonl").read_text().splitlines()]
    ids = {r["item_id"] for r in rows}
    if len(rows) != len(gold) or ids != gold.keys():
        raise ValueError("The SubQ choice run must cover each frozen item exactly once")
    for row in rows:
        if row["model"] != MODEL or row["gold"] != gold[row["item_id"]] or row["choice"] not in tuple(LETTERS):
            raise ValueError(f"Invalid SubQ decision for {row['item_id']}")
    return sum(r["choice"] == r["gold"] for r in rows), len(rows)


def main():
    key = os.environ.get("SUBQ_API_KEY") or getpass.getpass("SubQ credential: ")
    items = json.loads(BANK.read_text())["items"]
    OUT.mkdir(exist_ok=True)
    for model in MODELS:
        path = OUT / f"{model}.jsonl"
        seen = {json.loads(line)["item_id"] for line in path.read_text().splitlines()} if path.exists() else set()
        with path.open("a") as stream, concurrent.futures.ThreadPoolExecutor(16) as pool:
            futures = [pool.submit(decide, model, it, key) for it in items if it["item_id"] not in seen]
            for count, future in enumerate(concurrent.futures.as_completed(futures), 1):
                stream.write(json.dumps(future.result()) + "\n")
                stream.flush()
                if count % 200 == 0:
                    print(model, count + len(seen), flush=True)


if __name__ == "__main__":
    main()
