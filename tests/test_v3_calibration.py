"""Independent checks against the frozen v3 release, including the plotted series."""

import csv
import json
import math
import statistics
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from anpi_v2 import build_v3_page as v3
from anpi_v2 import evidence
from anpi_v2.writeup_numbers import WB_ANCHOR_DIR, WB_NAME
from build_anpaure_index_v1 import MODEL_META, load_traces


class V3Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(v3.OUT_JSON.read_text())
        cls.meta = data["meta"]
        cls.by = {m["name"]: m for m in data["models"]}

    def test_general_uses_chat_rankings_and_full_document_bpb(self):
        items = json.loads((v3.ROOT / "runs/anpaure_v1_n1000.json").read_text())["items"]
        ids = {i["item_id"] for i in items}
        accepted = 0
        for name, m in self.by.items():
            ranks, _ = load_traces(m["model_id"], ids)
            accepted += len(ranks)
            first = sum(r["gold_rank"] == 1 for r in ranks)
            self.assertAlmostEqual(100 * first / len(ranks), m["v1_top1"], delta=0.055, msg=name)
        self.assertEqual(accepted, 98134)
        for slug, name in WB_NAME.items():
            if name in self.by:
                raw = json.loads(evidence.text(WB_ANCHOR_DIR / f"{slug}__tinker.json"))
                self.assertEqual(len(raw["per_doc"]), 1000)
                bits = math.fsum(r["nll"] for r in raw["per_doc"]) / math.log(2)
                nbytes = sum(r["bytes"] for r in raw["per_doc"])
                self.assertAlmostEqual(bits / nbytes, self.by[name]["anpi_bpb"], delta=0.00006)

    def test_telemetry_and_minimum_sample(self):
        docs = json.loads(v3.BENCH_PATH.read_text())["docs"]
        rows = [{"doc_id": d["doc_id"], "ok": True, "r_tok": 0, "n_correct": 5} for d in docs[:69]]
        rows += [dict(rows[-1], doc_id=docs[69]["doc_id"], r_tok=1)]
        for i, value in enumerate([120, None, -1, False], 70):
            rows.append(dict(rows[-1], doc_id=docs[i]["doc_id"], r_tok=value))
        rows.append({"doc_id": docs[74]["doc_id"], "ok": True, "n_correct": 9})
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(v3, "TRACE_DIR", Path(tmp)),
            patch.object(
                v3, "HARD_FILES", [("Step 5", "sample"), ("Other", "sample"), ("Missing", "absent")]
            ),
        ):
            (Path(tmp) / "sample").write_text("\n" + "\n".join(map(json.dumps, rows)))
            self.assertEqual(v3.load_hard_accs(), ({"Step 5": 0.5}, {"Step 5": 70}))

    def test_current_chart_membership_and_release_copy(self):
        h = self.meta["honest"]
        rows = h["open_whitebox"]
        current = [r for r in rows if r["group"] == "calibration"]
        self.assertEqual(len(current), 10)
        self.assertEqual({r["name"] for r in current}, set(WB_NAME.values()) & self.by.keys())
        self.assertTrue(all(r["version"] == "v3" for r in current))
        self.assertEqual(
            Counter((r["version"], r["group"]) for r in rows),
            {("v3", "calibration"): 10},
        )
        self.assertEqual(
            [{k: v for k, v in r.items() if k not in {"version", "group"}} for r in current],
            h["general"]["tinker"]["rows"],
        )
        self.assertAlmostEqual(
            statistics.mean(abs(100 * (r["predicted"] / r["measured"] - 1)) for r in current),
            1.78,
            delta=0.01,
        )
        self.assertEqual(v3.OUT_V3.read_bytes(), v3.OUT_IDX.read_bytes())
        page = v3.OUT_V3.read_text()
        self.assertNotIn("%%", page)
        for obsolete in (
            "4.35%",
            "openHeldOutChart",
            "Historical v2 holdout",
            "v1 archive",
            "The previous version of the index",
            "for the earlier results",
            "historical_v2",
            "mean_abs_all",
            "Qwen3.5-397B",
            "base_pair",
        ):
            self.assertNotIn(obsolete, page)
            self.assertNotIn(obsolete, v3.OUT_JSON.read_text())
        self.assertNotIn("Code-Hard completion", page)
        self.assertNotIn("models with all 82 excerpts scored", page)
        self.assertEqual(h["general"]["elie"]["matched_v2_mape"], 1.84)
        self.assertEqual(h["general"]["tinker"]["matched_v2_mape"], 1.84)
        for phrase in [
            "1.80% on 13 Elie",
            "1.78% on the 10 Tinker",
            "1,060 documents",
            "1.78&ndash;1.80%",
            "23 lab-held-out comparisons across 17 distinct",
            "101 of 103",
            "5,820",
            "m.n_missing_v2",
        ]:
            self.assertIn(phrase, page)
        self.assertEqual(self.by["Claude Fable 5"]["n_missing_v2"], 6)
        self.assertEqual(self.by["Claude Fable 5"]["n_hard_ok"], 79)
        manifest = json.loads(v3.BENCH_PATH.read_text())
        docs = manifest["docs"]
        self.assertEqual(len({d["url"] for d in docs}), 67)
        self.assertEqual(Counter(d["published"][:7] for d in docs), {"2026-11": 22, "2026-12": 60})
        self.assertEqual(manifest["total_blanks"], 820)
        self.assertEqual(manifest["ext_counts"], Counter(d["ext"] for d in docs))

    def general_chart_targets(self):
        from anpi_v2.run_code_hard_tinker import unmask_doc

        corpus = v3.ROOT / "data/anpaure_v1_corpus_1000.jsonl"
        original = [r["text"] for r in map(json.loads, corpus.read_text().splitlines()) if r["domain"] == "code"]
        bank = json.loads(v3.BENCH_PATH.read_text())["docs"]
        fresh = {r["doc_id"] for r in bank if not any(unmask_doc(r) in text for text in original)}
        self.assertEqual(len(fresh), 60)
        with (v3.ROOT / "runs/anpi_v3_general_code60.csv").open(encoding="utf-8") as f:
            extra = list(csv.DictReader(f))
        self.assertEqual(len(extra), 600)
        measured = {}
        for slug, name in WB_NAME.items():
            if name not in self.by:
                continue
            new = [r for r in extra if r["model"] == name]
            self.assertCountEqual([r["doc_id"] for r in new], fresh)
            base = json.loads(evidence.text(WB_ANCHOR_DIR / f"{slug}__tinker.json"))["per_doc"]
            bits = math.fsum(float(r["nll"]) for r in base + new) / math.log(2)
            measured[name] = bits / sum(int(r["bytes"]) for r in base + new)
        return measured

    def test_independent_lab_folds_and_domain_specific_scatter(self):
        parsed = json.loads((v3.ROOT / "runs/elie_pretraining_index_parsed.json").read_text())
        h = self.meta["honest"]
        self.assertEqual((h["sigma_x_n"], h["n_distinct"]), (23, 17))
        archive = json.loads((v3.ROOT / "runs/anpi_v2_calibrated.json").read_text())
        self.assertNotIn("historical_v2", h)
        self.assertNotIn("blind", h)
        refs = {m["name"]: m for m in archive["models"]} | self.by
        cloze = {n: math.log1p(-m["acc_ci"] / 100) for n, m in refs.items()}
        first = {n: -statistics.NormalDist().inv_cdf(m["v1_top1"] / 100) for n, m in refs.items()}

        def standardize(axis, lab, names):
            values = [axis[k] for k in h["standardization_anchors"] if refs[k]["lab"] != lab]
            center, spread = statistics.mean(values), statistics.stdev(values)
            return {k: (axis[k] - center) / spread for k in names}

        for domain, sigma_key in [("code", "sigma_x_code"), ("general", "sigma_x")]:
            residuals = []
            x = {n: math.log1p(-m["code_acc"] / 100) for n, m in self.by.items()}
            for source, field, size in [("tinker", "anpi_bpb", 10), ("elie", "elie_bpb", 13)]:
                y = {n: m[field] for n, m in self.by.items() if m[field] is not None and "gpt-oss" not in n}
                if domain == "code" and source == "tinker":
                    for slug, n in WB_NAME.items():
                        if n in y:
                            entry = json.loads(evidence.text(WB_ANCHOR_DIR / f"{slug}__tinker.json"))
                            y[n] = entry["summary"]["domains"]["code"]["bpb"]
                elif domain == "code":
                    y = {n: parsed[MODEL_META[self.by[n]["model_id"]][-1]]["code_bpb"] for n in y}
                scatter_targets = y
                if domain == "general" and source == "tinker":
                    y = self.general_chart_targets()
                group = h[domain][source]
                self.assertEqual(len(y), size)
                self.assertEqual(group["n"], size)
                self.assertCountEqual([r["name"] for r in group["rows"]], y.keys())
                errors = []
                for r in group["rows"]:
                    n = r["name"]
                    self.assertEqual(r["measured"], y[n])
                    train = [k for k in y if self.by[k]["lab"] != self.by[n]["lab"]]
                    if domain == "general":
                        c = standardize(cloze, self.by[n]["lab"], y)
                        t = standardize(first, self.by[n]["lab"], y)
                        x = {k: (c[k] + t[k]) / 2 for k in y}
                    slope, intercept = statistics.linear_regression(
                        [x[k] for k in train], [math.log(y[k]) for k in train]
                    )
                    pred = intercept + x[n] * slope
                    self.assertEqual(round(math.exp(pred), 4), r["predicted"])
                    # The chart expansion leaves the leaderboard's interval calibration unchanged.
                    b, a = statistics.linear_regression(
                        [x[k] for k in train], [math.log(scatter_targets[k]) for k in train]
                    )
                    residuals.append((a + b * x[n] - math.log(scatter_targets[n])) / b)
                    errors.append(abs(math.exp(pred) / y[n] - 1) * 100)
                self.assertEqual(group["mape"], round(statistics.mean(errors), 2))
            rms = math.sqrt(statistics.mean(v * v for v in residuals))
            self.assertAlmostEqual(h[sigma_key], rms, places=12)
        self.assertEqual(self.meta["code_shared_fit"]["sigma_x"], round(h["sigma_x_code"], 4))
        self.assertAlmostEqual(h["sigma_x_code"], 0.08309637602294004, places=12)
        self.assertAlmostEqual(h["sigma_x"], 0.2325991571524741, places=12)
