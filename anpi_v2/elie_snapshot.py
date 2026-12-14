"""Extract ANPI's two reference sets from a saved Elie Bakouch index page.

Source https://eliebak.com/pretraining-index . Keep the publisher's default
r < -2 filter, original code with comments, and equal weight per source.
Only numeric source means and provenance are retained. No network access.
"""
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

SNAPSHOT = Path(__file__).resolve().parents[1] / "runs/anpi_v3_elie.json"
UNCH = ("unch-code", "unch-papers", "unch-news", "unch-fiction", "unch-reference")


def extract(html, ids):
    raw = html.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    data = json.loads(raw)
    drop = data["drop"]["2"]
    changed = {idx: j for j, idx in enumerate(drop["ci"])}
    result = {}
    for i, model in enumerate(data["models"]):
        if model["id"] not in ids:
            continue
        pools = defaultdict(list)
        for idx, c in enumerate(data["cells"]):
            source = c["s"]
            if c["v"] or source.split("/")[0] not in ("code", *UNCH):
                continue
            if idx in changed:
                j = changed[idx]
                v, b = drop["bpb"][i][j], drop["b"][j]
            else:
                v, b = data["bpb"][i][idx], c["b"]
            if v is not None and b > 0:
                pools[source].append((v * b, b))
        result[model["id"]] = {
            "repo": model["repo"],
            "sources": {key: math.fsum(x for x, _ in pairs) / sum(b for _, b in pairs)
                        for key, pairs in sorted(pools.items())},
        }
    assert result.keys() == set(ids)
    return {"source": "https://eliebak.com/pretraining-index", "built": data["meta"]["built"],
            "drop": 2, "models": result}


def targets(model):
    """Code repositories alone and Uncheatable Eval's five equal-weight groups."""
    groups = defaultdict(list)
    for source, bpb in model["sources"].items():
        groups[source.split("/")[0]].append(bpb)
    return mean(groups["code"]), mean(mean(groups[g]) for g in UNCH)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("output", type=Path, nargs="?", default=SNAPSHOT)
    args = parser.parse_args()
    ids = json.loads(SNAPSHOT.with_name("elie_pretraining_index_parsed.json").read_text())
    snapshot = extract(args.html.read_text(encoding="utf-8"), ids)
    args.output.write_text(json.dumps(snapshot, indent=2, sort_keys=True) + "\n")
