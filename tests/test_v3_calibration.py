"""Independent checks against the frozen v3 release, including the plotted series."""

import csv
import json
import math
import re
import runpy
import statistics
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from anpi_v2 import build_v3_page as v3
from anpi_v2 import evidence, V2_SUMMARY_PATH, V2_TRACE_DIR
from anpi_v2.calibration import _T975
from anpi_v2.writeup_numbers import WB_ANCHOR_DIR, WB_NAME
from build_anpaure_index_v1 import MODEL_META, load_traces


def intellect4_prompt(data, bank, i, prompt, row):
    """Reconstruct a request from synthetic examples, format cues and a single masked test item."""
    params = data["templates"][data["modes"][bank][row["mode"]]]
    name = params["tool"]
    turns = []
    for j, (q, answer) in enumerate(data["examples"][params["examples"]]):
        turns.append((q, answer, f"call_{2 * j + 1}"))
    if bank == "rank":
        start = i % 8
        turns = turns[start:] + turns[:start]
    turns.append((params["before"] + prompt + params["after"], None, f"call_{2 * len(turns) + 1}"))
    messages = [dict(role="system", content=params["system"])]
    for question, answer, call_id in turns:
        call = dict(id=call_id, type="function", function=dict(name=name, arguments="{}"))
        messages.append(dict(role="user", content=question))
        messages.append(dict(role="assistant", content=params["assistant"], tool_calls=[call]))
        messages.append(dict(role="tool", tool_call_id=call_id, name=name, content=params["instruction"]))
        if answer is not None:
            messages.append(dict(role="assistant", content=answer))
    tool = dict(type="function", function=dict(name=name, parameters=dict(type="object", properties={})))
    return dict(**data["route"], model=data["model"], temperature=row["temperature"],
                max_tokens=48 if bank == "rank" else 160, messages=messages, tools=[tool])


class V3Validation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = json.loads(v3.OUT_JSON.read_text())
        cls.meta = data["meta"]
        cls.by = {m["name"]: m for m in data["models"]}

    def test_general_uses_chat_rankings_and_full_document_bpb(self):
        items = json.loads((v3.ROOT / "runs/anpaure_v1_n1000.json").read_text())["items"]
        ids = {i["item_id"]: i["gold_idx"] for i in items}
        accepted = 0
        for name, m in self.by.items():
            ranks, _ = load_traces(m["model_id"], set(ids))
            accepted += len(ranks)
            first = 0
            for row in ranks:
                letters = [ord(x) - 65 for x in re.findall("[A-H]", row["raw"])]
                self.assertEqual(sorted(letters), list(range(8)))
                position = letters.index(ids[row["item_id"]]) + 1
                self.assertEqual(position, row["gold_rank"])
                first += position == 1
            self.assertEqual((first, len(ranks)), (m["n_first"], m["n_ranked"]), name)
            self.assertAlmostEqual(100 * first / len(ranks), m["v1_top1"], places=12)
        self.assertEqual(accepted, 104798)
        for name, pct in [("GPT-6.3 Astra", 59.7), ("GPT-5.1", 29.5), ("Nemotron 3.5 Super VL Base", 22.7)]:
            self.assertEqual(round(self.by[name]["v1_top1"], 1), pct)

    def test_exact_cloze_inputs_and_tied_ranks(self):
        bank = json.loads((v3.ROOT / "runs/anpi_v2_cloze_500.json").read_text())["docs"]
        keep = {d["doc_id"]: [(i, a.lower()) for i, a in enumerate(d["answers"]) if
                d["domain"] != "code" or not re.search(r"\b" + re.escape(a) + r"\b", d["masked_text"], re.I)]
                for d in bank}
        self.assertEqual(sum(map(len, keep.values())), 4694)
        self.assertEqual(sum(m["n_scored_blanks"] for m in self.by.values()), 605826)
        self.assertEqual(sum(m["empty_scored_blanks"] for m in self.by.values()), 1359)
        for name, row in self.by.items():
            directory = v3.V3_CLOZE_DIR if row["model_id"] in v3.V3_ONLY else V2_TRACE_DIR
            path = directory / (row["model_id"].replace("/", "__").replace(":", "_") + ".jsonl")
            hits, totals = Counter(), Counter()
            for r in evidence.rows(path):
                if not r["ok"]:
                    continue
                pairs = keep[r["doc_id"]]
                totals[r["domain"]] += len(pairs)
                hits[r["domain"]] += sum(r["preds"][i].lower() == a for i, a in pairs)
            self.assertEqual(sum(totals.values()) + row["n_hard_ok"] * 10, row["n_scored_blanks"])
            for dom in totals:
                pct = 100 * hits[dom] / totals[dom]
                if dom == "code":
                    self.assertAlmostEqual(pct, row["code_acc_v2"], places=12)
                    pct = (694 * pct + 820 * row["code_acc_hard"]) / 1514
                    self.assertAlmostEqual(pct, row["code_acc"], places=12)
                self.assertAlmostEqual(pct, row["domains"][dom], places=12)
            self.assertAlmostEqual(row["acc_ci"], statistics.mean(row["domains"].values()), places=12)
            for axis, field in [("x_code", "code_rank"), ("x_dual", "rank")]:
                self.assertEqual(row[field], 1 + sum(m[axis] < row[axis] for m in self.by.values()), name)
        self.assertEqual(len({r["code_rank"] for r in self.by.values()}), 100)

    def test_december_flash_is_an_independent_black_box_measurement(self):
        from anpi_v2.run_cloze_v2 import parse_cloze_output
        from anpi_v2.run_code_hard_openai import parse_10

        mid = "deepseek/deepseek-v4.1-flash-1214"
        m = self.by["DeepSeek V4.1 Flash (1214)"]
        self.assertEqual(m["model_id"], mid)
        self.assertFalse(m["anpi_exact"] or m["is_elie"])
        self.assertIsNone(m["anpi_bpb"])
        self.assertIsNone(m["elie_bpb"])
        self.assertTrue(self.by["DeepSeek V4.1 Flash (1017)"]["anpi_exact"])
        self.assertNotIn(m["name"], self.meta["honest"]["standardization_anchors"])
        slug = mid.replace("/", "__") + ".jsonl"
        for folder, count in [(v3.ROOT / "runs/anpaure_v1_traces", 954),
                              (v3.V3_CLOZE_DIR, 500), (v3.TRACE_DIR, 82)]:
            rows = evidence.rows(folder / slug)
            self.assertEqual(len(rows), count)
            for row in rows:
                self.assertEqual((row["model_id"], row["provider"]), (mid, "Cloudflare"))
                self.assertFalse(row["cot_leak"])
                self.assertEqual(row["finish_reason"], "stop")
                for field in ("raw_r_tok", "r_tok"):
                    self.assertIs(type(row[field]), int)
                    self.assertEqual(row[field], 0)
                if folder == v3.V3_CLOZE_DIR:
                    parsed = parse_cloze_output(row["raw"])
                    self.assertEqual(row["preds"], [parsed.get(i, "") for i in range(1, 11)])
                elif folder == v3.TRACE_DIR:
                    self.assertEqual(row["preds"], parse_10(row["raw"]))
        row = rows[0]
        with self.assertRaises(ValueError):
            v3.check_live_rows(mid, [row, row], {row["doc_id"]})
        for invalid in ({"raw_r_tok": None}, {"r_tok": False}, {"r_tok": 1}, {"cot_leak": True},
                        {"provider": "other"}, {"model_id": self.by["DeepSeek V4.1 Flash (1017)"]["model_id"]}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                v3.check_live_rows(mid, [dict(row, **invalid)], {row["doc_id"]})

    def test_claude_56_scored_responses(self):
        from anpi_v2.run_cloze_v2 import parse_cloze_output
        from anpi_v2.run_code_hard_openai import parse_10

        for variant, first, code, hard in [("Opus", 539, 1181, 630), ("Sonnet", 376, 1053, 570)]:
            m = self.by[f"Claude {variant} 5.6"]
            mid = f"anthropic/claude-{variant.lower()}-5.6"
            self.assertEqual((m["model_id"], m["lab"], m["n_first"]), (mid, "Anthropic", first))
            self.assertEqual((m["n_hard_ok"], m["n_missing_v2"]), (82, 1))
            self.assertAlmostEqual(m["code_acc"], 100 * code / 1514)
            self.assertAlmostEqual(m["code_acc_hard"], 100 * hard / 820)
            self.assertIsNone(m["anpi_bpb"])
            requests = set()
            for folder, count in [(v3.RANK_TRACE_DIR, 947), (v3.V3_CLOZE_DIR, 499), (v3.TRACE_DIR, 82)]:
                rows = evidence.rows(folder / (v3.slug_for(mid) + ".jsonl"))
                self.assertEqual(len(rows), count)
                for row in rows:
                    self.assertEqual((row["model_id"], row["provider"]), (mid, "Anthropic"))
                    self.assertEqual(row["zero_cot_mode"], "minimal")
                    self.assertRegex(row["request_sha256"], r"^[0-9a-f]{64}$")
                    requests.add(row["request_sha256"])
                    if folder == v3.V3_CLOZE_DIR:
                        parsed = parse_cloze_output(row["raw"])
                        self.assertEqual(row["preds"], [parsed.get(i, "") for i in range(1, 11)])
                    elif folder == v3.TRACE_DIR:
                        self.assertEqual(row["preds"], parse_10(row["raw"]))
            self.assertEqual(len(requests), 1528)

    def test_intellect4_accepted_responses_and_prompt_replay(self):
        import hashlib
        import run_anpaure_v1 as ranking
        from anpi_v2 import run_cloze_v2 as cloze
        from anpi_v2.run_code_hard_openai import parse_10

        mid = "prime-intellect/intellect-4"
        model = self.by["INTELLECT-4"]
        self.assertEqual((model["model_id"], model["lab"], model["access"]), (mid, "Prime Intellect", "open"))
        self.assertNotIn(model["name"], self.meta["honest"]["standardization_anchors"])
        self.assertFalse(model["anpi_exact"] or model["is_elie"])
        self.assertIsNone(model["anpi_bpb"])
        self.assertIsNone(model["elie_bpb"])
        self.assertEqual((model["n_first"], model["empty_scored_blanks"]), (232, 8))
        self.assertAlmostEqual(model["code_acc"], 100 * 487 / 1514)
        self.assertAlmostEqual(model["code_acc_hard"], 100 * 223 / 820)
        config = json.loads((v3.ROOT / "runs/anpi_v3_intellect4_prompts.json").read_text())
        self.assertEqual(config["model"], mid)
        self.assertEqual(config["route"]["provider"]["only"], ["primeintellect/mxfp8"])
        self.assertFalse(config["route"]["provider"]["allow_fallbacks"])
        self.assertEqual(config["route"]["reasoning"], {"effort": "minimal"})
        # The eight examples place each letter in each rank exactly once.
        for name in set(config["modes"]["rank"].values()):
            examples = config["examples"][config["templates"][name]["examples"]]
            columns = list(zip(*(answer.split(",") for _, answer in examples), strict=True))
            self.assertEqual(len(columns), 8)
            for column in columns:
                self.assertEqual(sorted(column), list("ABCDEFGH"))
        requests = set()
        for bank, folder, corpus, count in [
            ("rank", v3.RANK_TRACE_DIR, v3.RANK_BANK, 954),
            ("original", v3.V3_CLOZE_DIR, cloze.BENCH_PATH, 500),
            ("hard", v3.TRACE_DIR, v3.BENCH_PATH, 82),
        ]:
            rows = evidence.rows(folder / (v3.slug_for(mid) + ".jsonl"))
            questions = json.loads(corpus.read_text())["items" if bank == "rank" else "docs"]
            self.assertEqual(len(rows), count)
            for i, (row, item) in enumerate(zip(rows, questions, strict=True)):
                key = "item_id" if bank == "rank" else "doc_id"
                self.assertEqual(row[key], item[key])
                self.assertEqual((row["model_id"], row["provider"]), (mid, "PrimeIntellect"))
                self.assertEqual(row["zero_cot_mode"], "minimal_tool_format")
                self.assertEqual(row["finish_reason"], "stop")
                self.assertIs(row["cot_leak"], False)
                for field in ("r_tok", "raw_r_tok"):
                    self.assertIs(type(row[field]), int)
                    self.assertEqual(row[field], 0)
                if bank == "rank":
                    prompt = ranking.make_user_prompt(item)
                elif bank == "original":
                    prompt = cloze.make_user_prompt(item)
                    parsed = cloze.parse_cloze_output(row["raw"])
                    self.assertEqual(row["preds"], [parsed.get(j, "") for j in range(1, 11)])
                else:
                    prompt = item["masked_text"]
                    self.assertEqual(row["preds"], parse_10(row["raw"]))
                body = intellect4_prompt(config, bank, i, prompt, row)
                digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
                self.assertEqual(digest, row["request_sha256"])
                requests.add(digest)
        self.assertEqual(len(requests), 1536)

    def test_helium_zero_reasoning_google_route(self):
        from anpi_v2.run_cloze_v2 import parse_cloze_output
        from anpi_v2.run_code_hard_openai import parse_10

        mid = "google/gemini-helium"
        m = self.by["Gemini Helium"]
        self.assertEqual((m["model_id"], m["lab"], m["access"]), (mid, "Google", "closed"))
        self.assertNotIn(m["name"], self.meta["honest"]["standardization_anchors"])
        self.assertFalse(m["anpi_exact"] or m["is_elie"])
        self.assertIsNone(m["anpi_bpb"])
        self.assertIsNone(m["elie_bpb"])
        self.assertEqual((m["n_first"], m["empty_scored_blanks"]), (431, 3))
        self.assertAlmostEqual(m["code_acc"], 100 * 997 / 1514)
        self.assertAlmostEqual(m["code_acc_hard"], 100 * 507 / 820)
        requests = set()
        modes = Counter()
        for folder, count in [(v3.RANK_TRACE_DIR, 954), (v3.V3_CLOZE_DIR, 500), (v3.TRACE_DIR, 82)]:
            rows = evidence.rows(folder / (v3.slug_for(mid) + ".jsonl"))
            self.assertEqual(len(rows), count)
            for row in rows:
                self.assertEqual((row["model_id"], row["provider"]), (mid, "Google"))
                self.assertEqual(row["zero_cot_mode"], "minimal")
                self.assertEqual(row["finish_reason"], "stop")
                self.assertIs(row["cot_leak"], False)
                for key in ("r_tok", "raw_r_tok"):
                    self.assertIs(type(row[key]), int)
                    self.assertEqual(row[key], 0)
                modes[row["mode"]] += 1
                self.assertRegex(row["request_sha256"], r"^[0-9a-f]{64}$")
                requests.add(row["request_sha256"])
                if folder == v3.V3_CLOZE_DIR:
                    parsed = parse_cloze_output(row["raw"])
                    self.assertEqual(row["preds"], [parsed.get(i, "") for i in range(1, 11)])
                elif folder == v3.TRACE_DIR:
                    self.assertEqual(row["preds"], parse_10(row["raw"]))
        self.assertEqual(len(requests), 1536)
        self.assertEqual(modes, {"minimal": 1536})

    def test_ernie_flash_is_scored_from_baidu_zero_reasoning_responses(self):
        from anpi_v2.run_cloze_v2 import parse_cloze_output
        from anpi_v2.run_code_hard_openai import parse_10

        mid = "baidu/ernie-5.5-flash-preview"
        m = self.by["ERNIE 5.5 Flash Preview"]
        self.assertEqual((m["model_id"], m["lab"], m["access"]), (mid, "Baidu", "open"))
        self.assertNotIn(m["name"], self.meta["honest"]["standardization_anchors"])
        self.assertFalse(m["anpi_exact"] or m["is_elie"])
        self.assertIsNone(m["anpi_bpb"])
        self.assertIsNone(m["elie_bpb"])
        self.assertEqual((m["n_first"], m["empty_scored_blanks"]), (215, 13))
        self.assertAlmostEqual(m["code_acc"], 100 * 456 / 1514)
        self.assertAlmostEqual(m["code_acc_hard"], 100 * 209 / 820)
        requests = set()
        for folder, count in [(v3.RANK_TRACE_DIR, 954), (v3.V3_CLOZE_DIR, 500), (v3.TRACE_DIR, 82)]:
            rows = evidence.rows(folder / (v3.slug_for(mid) + ".jsonl"))
            self.assertEqual(len(rows), count)
            for row in rows:
                self.assertEqual((row["model_id"], row["provider"]), (mid, "Baidu"))
                self.assertEqual(row["zero_cot_mode"], "disabled")
                self.assertEqual(row["finish_reason"], "stop")
                self.assertIs(row["cot_leak"], False)
                for key in ("r_tok", "raw_r_tok"):
                    self.assertIs(type(row[key]), int)
                    self.assertEqual(row[key], 0)
                mode = "numbered" if row["doc_id"] == "reference_wiki_08dd4aea63f1" and folder == v3.V3_CLOZE_DIR else "off"
                self.assertEqual(row["mode"], mode)
                self.assertRegex(row["request_sha256"], r"^[0-9a-f]{64}$")
                requests.add(row["request_sha256"])
                if folder == v3.V3_CLOZE_DIR:
                    parsed = parse_cloze_output(row["raw"])
                    self.assertEqual(row["preds"], [parsed.get(i, "") for i in range(1, 11)])
                elif folder == v3.TRACE_DIR:
                    self.assertEqual(row["preds"], parse_10(row["raw"]))
        self.assertEqual(len(requests), 1536)

    def test_mistral_flash_prefill_and_telemetry(self):
        from anpi_v2.run_cloze_v2 import parse_cloze_output
        from anpi_v2.run_code_hard_openai import parse_10

        mid = "mistralai/mistral-5-flash"
        m = self.by["Mistral 5 Flash"]
        self.assertEqual((m["model_id"], m["lab"], m["access"]), (mid, "Mistral", "open"))
        self.assertFalse(m["anpi_exact"] or m["is_elie"])
        self.assertIsNone(m["anpi_bpb"])
        self.assertIsNone(m["elie_bpb"])
        self.assertNotIn(m["name"], self.meta["honest"]["standardization_anchors"])
        requests = set()
        for folder, count in [(v3.RANK_TRACE_DIR, 954), (v3.V3_CLOZE_DIR, 500), (v3.TRACE_DIR, 82)]:
            rows = evidence.rows(folder / (v3.slug_for(mid) + ".jsonl"))
            self.assertEqual(len(rows), count)
            for r in rows:
                self.assertEqual((r["model_id"], r["provider"]), (mid, "Mistral"))
                self.assertIs(r["cot_leak"], False)
                self.assertEqual(r["finish_reason"], "stop")
                self.assertEqual(r["zero_cot_mode"], "assistant_prefill")
                self.assertEqual(r["reasoning_effort"], "low")
                for field in ("r_tok", "raw_r_tok"):
                    self.assertIs(type(r[field]), int)
                    self.assertEqual(r[field], 0)
                self.assertRegex(r["request_sha256"], r"^[0-9a-f]{64}$")
                requests.add(r["request_sha256"])
                prefix = "Ranking:" if folder == v3.RANK_TRACE_DIR else "1:"
                self.assertEqual(r["assistant_prefill"].rstrip(), prefix)
                self.assertTrue(r["provider_content"].startswith(prefix))
                if folder == v3.RANK_TRACE_DIR:
                    self.assertEqual(r["raw"], r["provider_content"].removeprefix(prefix).strip())
                    self.assertRegex(r["raw"], r"^[A-H](?:\s*,\s*[A-H]){7}$")
                else:
                    self.assertEqual(r["raw"], r["provider_content"].strip())
                    if folder == v3.TRACE_DIR:
                        self.assertEqual(parse_10(r["raw"]), r["preds"])
                    else:
                        parsed = parse_cloze_output(r["raw"])
                        self.assertEqual([parsed.get(i, "") for i in range(1, 11)], r["preds"])
        self.assertEqual(len(requests), 1536)

    def test_telemetry_and_minimum_sample(self):
        docs = json.loads(v3.BENCH_PATH.read_text())["docs"]
        rows = [{"doc_id": d["doc_id"], "ok": True, "r_tok": 0, "n_correct": 5,
                 "preds": d["answers"][:5] + [""] * 5} for d in docs[:69]]
        rows += [dict(rows[-1], doc_id=docs[69]["doc_id"], preds=docs[69]["answers"][:5] + [""] * 5, r_tok=1)]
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

            for invalid in (rows[:1] * 2, [dict(rows[0], preds=[])], [dict(rows[0], n_correct=9)]):
                (Path(tmp) / "sample").write_text("\n".join(map(json.dumps, invalid)))
                with self.assertRaises(ValueError):
                    v3.load_hard_accs()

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
            1.76,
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
        self.assertEqual(round(h["general"]["elie"]["matched_v2_mape"], 2), 1.85)
        self.assertEqual(round(h["general"]["tinker"]["matched_v2_mape"], 2), 1.83)
        for phrase in [
            "1.80% on 13 Elie",
            "1.76% on the 10 Tinker",
            "1,060 documents",
            "1.76&ndash;1.80%",
            'id="versionBtn"',
            'id="versionList" hidden',
            'href="#citation">Cite</a>',
            '<section id="citation"',
            '<pre id="citationText">@misc{anpaure2026anpi,',
            '{{Anpaure Pretraining Index (ANPI)}}',
            '{https://pretraining-index.github.io/}',
            'Copy BibTeX</button>',
            "3.80%",
            "23 lab-held-out comparisons across 17 distinct",
            "108 of 110",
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

        payload = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
        self.assertEqual(payload, json.loads(v3.OUT_JSON.read_text()))
        self.assertIn("H.code_hard.rows", page)
        self.assertNotIn("21 of the ten", (v3.ROOT / "WRITEUP.md").read_text())

    def tinker_targets(self):
        from anpi_v2.run_code_hard_tinker import unmask_doc

        bank = json.loads(v3.BENCH_PATH.read_text())["docs"]
        corpus = v3.ROOT / "data/anpaure_v1_corpus_1000.jsonl"
        original = [r for r in map(json.loads, corpus.read_text().splitlines()) if r["domain"] == "code"]
        fresh, exact, prefix = set(), 0, 0
        for doc in bank:
            text = unmask_doc(doc)
            matches = [r for r in original if text in r["text"] or r["text"] in text]
            if not matches:
                fresh.add(doc["doc_id"])
                continue
            self.assertEqual(len(matches), 1)
            self.assertEqual(doc["url"], matches[0]["url"])
            self.assertTrue(matches[0]["text"].startswith(text))
            exact += matches[0]["text"] == text
            prefix += matches[0]["text"] != text
        self.assertEqual((len(fresh), exact, prefix), (60, 13, 9))
        with (v3.ROOT / "runs/anpi_v3_tinker_hard82.csv").open() as f:
            measurements = list(csv.DictReader(f))
        self.assertEqual(len(measurements), 13 * 82)
        routes = self.meta["honest"]["tinker_routes"]
        results = {k: {} for k in ("general", "code", "code_hard")}
        for name, route in routes.items():
            slug = route.replace("/", "__").replace(":", "_")
            directory = WB_ANCHOR_DIR.parent / "bpb_tinker_blind" if "Super-VL" in slug else WB_ANCHOR_DIR
            raw = json.loads(evidence.text(directory / f"{slug}__tinker.json"))
            self.assertEqual(raw["model_id"], route)
            base = raw["per_doc"]
            hard = [r for r in measurements if r["route"] == route]
            self.assertCountEqual([r["doc_id"] for r in hard], [d["doc_id"] for d in bank])
            new = [r for r in hard if r["doc_id"] in fresh]
            code = [r for r in base if r["domain"] == "code"]
            self.assertEqual((len(base + new), len(code + new)), (1060, 260))
            for key, rows in [("general", base + new), ("code", code + new), ("code_hard", hard)]:
                bits = math.fsum(float(r["nll"]) for r in rows) / math.log(2)
                results[key][name] = bits / sum(int(r["bytes"]) for r in rows)
            self.assertAlmostEqual(results["general"][name], self.by[name]["anpi_bpb"], places=12)
        return results

    def test_independent_open_folds_predictions_and_intervals(self):
        h = self.meta["honest"]
        raw = json.loads((v3.ROOT / "runs/anpi_v3_elie.json").read_text())
        original = json.loads((v3.ROOT / "runs/elie_pretraining_index_parsed.json").read_text())
        self.assertEqual(raw["drop"], 2)
        parsed = {}
        for mid, model in raw["models"].items():
            sources = model["sources"]
            def group(g):
                return statistics.mean(v for k, v in sources.items() if k.startswith(g + "/"))
            code_bpb = group("code")
            general_bpb = statistics.mean(group("unch-" + g) for g in ["papers", "news", "code", "fiction", "reference"])
            self.assertAlmostEqual(general_bpb, original[mid]["unch_bpb"], places=12)
            self.assertEqual(len([k for k in sources if k.startswith("code/")]), 57)
            parsed[mid] = {"code_bpb": code_bpb, "unch_bpb": general_bpb}
        panel = set(WB_NAME.values()) & self.by.keys()
        all_tinker = self.tinker_targets()
        v2 = {m["model_id"]: m for m in json.loads(V2_SUMMARY_PATH.read_text())["models"]}
        v1 = {m["name"]: m for m in json.loads(v3.v2p.V1_CAL_PATH.read_text())["models"]}
        archived = json.loads((v3.ROOT / "runs/anpi_v2_calibrated.json").read_text())["models"]
        ids = {m["name"]: m["model_id"] for m in archived}
        self.assertEqual((h["sigma_x_n"], h["n_distinct"]), (23, 17))
        normal = statistics.NormalDist()

        def axis(n, old=False):
            if old or n not in self.by:
                return math.log1p(-v2[ids[n]]["acc_ci"]), -normal.inv_cdf(v1[n]["top1_pct"] / 100)
            m = self.by[n]
            return math.log1p(-m["acc_ci"] / 100), -normal.inv_cdf(m["n_first"] / m["n_ranked"])

        def standardized(lab, old=False):
            anchors = [axis(k, old) for k in h["standardization_anchors"] if v1[k]["lab"] != lab]
            params = [(statistics.mean(z), statistics.stdev(z)) for z in zip(*anchors)]
            return {n: statistics.mean((u - mean) / sd for u, (mean, sd) in zip(axis(n, old), params))
                    for n in self.by if not old or n in ids}

        for n, x in standardized(None).items():
            self.assertAlmostEqual(self.by[n]["x_dual"], x, places=12)
        code = {n: math.log1p(-m["code_acc"] / 100) for n, m in self.by.items()}

        def check(group, y, general, baseline=False):
            errors, residuals, covered = [], [], 0
            self.assertEqual(len(y), group["n"])
            self.assertCountEqual([r["name"] for r in group["rows"]], y.keys())
            for row in group["rows"]:
                n = row["name"]
                lab = self.by[n]["lab"]
                self.assertEqual(row["lab"], lab)
                self.assertAlmostEqual(row["measured"], y[n], places=13)
                train = [k for k in y if self.by[k]["lab"] != lab]
                x = standardized(lab, baseline) if general else code
                xs = [x[k] for k in train]
                b, a = statistics.linear_regression(xs, [math.log(y[k]) for k in train])
                pred = a + b * x[n]
                residuals.append((pred - math.log(y[n])) / b)
                errors.append(100 * abs(math.exp(pred) / y[n] - 1))
                if baseline:
                    continue
                df, mu = len(train) - 2, statistics.mean(xs)
                s2 = sum((math.log(y[k]) - a - b * x[k]) ** 2 for k in train) / df
                leverage = 1 / len(train) + (x[n] - mu) ** 2 / sum((v - mu) ** 2 for v in xs)
                half = _T975[df] * math.sqrt((1 + leverage) * s2)
                self.assertAlmostEqual(math.exp(pred), row["predicted"], places=12)
                for bound, sign in zip(row["interval"], [-1, 1]):
                    self.assertAlmostEqual(bound, math.exp(pred + sign * half), places=12)
                covered += abs(math.log(y[n]) - pred) <= half
            if not baseline:
                self.assertEqual(group["covered"], covered)
            key = "matched_v2_mape" if baseline else "mape"
            self.assertAlmostEqual(group[key], statistics.mean(errors), places=10)
            return residuals

        for domain, sigma in [("code", "sigma_x_code"), ("general", "sigma_x")]:
            residuals = []
            field = "unch_bpb" if domain == "general" else "code_bpb"
            elie = {n: parsed[MODEL_META[m["model_id"]][-1]][field] for n, m in self.by.items() if m["is_elie"]}
            self.assertEqual(len(elie), 13)
            for src, y in [("tinker", {n: all_tinker[domain][n] for n in panel}), ("elie", elie)]:
                group = h[domain][src]
                residuals.extend(check(group, y, domain == "general"))
                if domain == "general":
                    check(group, y, True, baseline=True)
            self.assertAlmostEqual(h[sigma], math.sqrt(statistics.mean(v * v for v in residuals)), places=12)
        check(h["code_hard"], {n: all_tinker["code_hard"][n] for n in panel}, False)
        for label, group in h["tinker_sensitivity"].items():
            for domain in ["general", "code_hard"]:
                y = {n: v for n, v in all_tinker[domain].items() if label == "all_matches" or "gpt-oss" not in n}
                check(group[domain], y, domain == "general")

    def test_frontier_wls_independent_design_matrix(self):
        # Fit a full design matrix (two intercepts and one slope), independently
        # of the builder's centered-sums implementation. Re-estimate weights in each fold.
        labels = [v3.OPENAI_LOSS, v3.ANTHROPIC_LOSS]
        x = {n: math.log1p(-m["code_acc"] / 100) for n, m in self.by.items()}
        sigma = self.meta["honest"]["sigma_x_code"]
        self.assertEqual(self.meta["code_shared_fit"]["sigma_x"], sigma)

        def solve(test=None):
            X, y, weights = [], [], []
            for i, lab in enumerate(labels):
                names = [n for n in lab if n != test]
                rows = [[int(i == 0), int(i == 1), x[n]] for n in names]
                target = np.log([lab[n] for n in names])
                _, rss, *_ = np.linalg.lstsq(np.array(rows)[:, [i, 2]], target, rcond=None)
                X.extend(rows)
                y.extend(target)
                weights.extend([(len(names) - 2) / rss.item()] * len(names))
            X, W = np.array(X), np.diag(weights)
            info = X.T @ W @ X
            return np.linalg.solve(info, X.T @ W @ y), np.linalg.inv(info)[2, 2]

        def verify(entry, i, n, params, held):
            beta, variance = params
            lab = labels[i]
            train = [k for k in lab if not held or k != n]
            df = len(train) - 2
            s2 = sum((math.log(lab[k]) - beta[i] - beta[2] * x[k]) ** 2 for k in train) / df
            deviation = x[n] - statistics.mean(x[k] for k in train)
            v = _T975[df] ** 2 * ((1 + 1 / len(train)) * s2 + variance * deviation ** 2)
            if not held and self.by[n]["lab"] != ["OpenAI", "Anthropic"][i]:
                v += (1.96 * beta[2] * sigma) ** 2
            z = beta[i] + beta[2] * x[n]
            self.assertAlmostEqual(entry["predicted" if held else "est"], math.exp(z), places=12)
            for bound, sign in zip(entry["interval"], [-1, 1]):
                self.assertAlmostEqual(bound, math.exp(z + sign * math.sqrt(v)), places=12)
            return math.exp(z)

        params = solve()
        for i, scale in enumerate(self.meta["code_scales"]):
            lab = labels[i]
            self.assertCountEqual([r["name"] for r in scale["holdouts"]], lab.keys())
            preds, covered = [], 0
            for r in scale["holdouts"]:
                n = r["name"]
                self.assertEqual(r["measured"], lab[n])
                pred = verify(r, i, n, solve(n), True)
                preds.append(100 * abs(pred / lab[n] - 1))
                covered += r["interval"][0] <= lab[n] <= r["interval"][1]
            self.assertEqual(covered, scale["loo_covered"])
            self.assertAlmostEqual(statistics.mean(preds), scale["loo_mape"], places=10)
            for n, m in self.by.items():
                entry = m["code_scales"][scale["key"]]
                self.assertEqual(entry["pub"], lab.get(n))
                self.assertAlmostEqual(m["x_code"], x[n], places=13)
                verify(entry, i, n, params, False)

    def test_elie_snapshot_filters_and_pools_before_averaging(self):
        sample = {
            "meta": {"built": "example"},
            "models": [{"id": "A", "repo": "lab/A"}, {"id": "B", "repo": "lab/B"}],
            "cells": [{"s": "code/project", "v": flag, "b": 8} for flag in [0, 0, 1, 0]],
            "bpb": [[1, 1, 1, 1]],
            "drop": {"2": {"ci": [0, 1], "b": [0, 2], "bpb": [[None, 0.5]]}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "snapshot.json"
            ids = json.loads((v3.ROOT / "runs/elie_pretraining_index_parsed.json").read_text())
            sample["models"] = [{"id": k, "repo": "lab/A"} for k in ids] + [sample["models"][1]]
            sample["bpb"] *= len(ids)
            sample["drop"]["2"]["bpb"] *= len(ids)
            html = Path(tmp) / "index.html"
            html.write_text('<script id="data" type="application/json">' + json.dumps(sample) + '</script>')
            with patch("sys.argv", ["elie_snapshot", str(html), str(output)]):
                runpy.run_path(v3.elie_snapshot.__file__, run_name="__main__")
            snapshot = json.loads(output.read_text())
            self.assertEqual(snapshot["models"].keys(), ids.keys())
            for m in snapshot["models"].values():
                self.assertEqual(m["sources"], {"code/project": 0.9})
