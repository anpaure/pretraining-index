import asyncio
import io
import json
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from anpi_v2 import evidence, run_cloze_v2 as runner, run_cloze_v2_special as special
from anpi_v2.trace_store import merge_results
from pplx_protocol_a.nce_bpb import is_strict_ranking, score_rank_nce_cv
from pplx_protocol_a.rank_stats import spearman
from real_bpb.scoring import sum_vllm_window_nll
from real_bpb.tinker_bpb import exact_conditional_logprob_tinker, fit_candidate_context


class TraceTests(unittest.TestCase):
    def test_astra63_release_uses_first_complete_zero_reasoning_answers(self):
        filename = "openai__gpt-6.3-astra.jsonl"
        cloze = evidence.rows(runner.TRACE_DIR / filename)
        ranks = evidence.rows(runner.ROOT / "runs/anpaure_v1_traces" / filename)
        self.assertEqual(len(cloze), 500)
        self.assertEqual(len(ranks), 954)
        for row in cloze + ranks:
            self.assertTrue(row["ok"])
            self.assertEqual(row["raw_r_tok"], 0)
            self.assertFalse(row["cot_leak"])
        for row in cloze:
            parsed = runner.parse_cloze_output(row["raw"])
            self.assertEqual([parsed[i] for i in range(1, 11)], row["preds"])
            for attempt in row.get("prior_attempts", []):
                self.assertTrue(attempt["r_tok"] > 0 or attempt["n_parsed"] < 10)
        for row in ranks:
            self.assertTrue(is_strict_ranking(row))
            self.assertTrue(all(a["r_tok"] > 0 for a in row.get("prior_attempts", [])))

    def test_limited_cached_runs_preserve_entire_file(self):
        doc = json.loads(runner.BENCH_PATH.read_text())["docs"][0]
        good = dict(doc_id=doc["doc_id"], domain=doc["domain"], ok=True, preds=doc["answers"])
        rows = [good, {"doc_id": "outside-query", "ok": False}]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            directory = Path(directory)
            for module, label in [(runner, "openrouter"), (special, "special"), (runner, "tinker")]:
                with self.subTest(label=label), patch.object(module, "TRACE_DIR", directory):
                    path = directory / "lab__model.jsonl"
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
                    original = path.read_bytes()
                    if label == "openrouter":
                        stats = runner.run_openrouter_model(("lab/model", "test", None, 1, 1), [doc], "")
                    elif label == "special":
                        stats = special.run_special_model(("lab/model", "test", "unused", 1), [doc], "")
                    else:
                        preset = next(iter(runner.TINKER_PRESETS))
                        stats = asyncio.run(runner.run_tinker_model((preset, "test", "lab/model"), [doc]))
                    self.assertEqual(stats["n_ok"], 1)
                    self.assertEqual(path.read_bytes(), original)

    def test_partial_merge_retries_and_failed_write(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            docs = [{"doc_id": key} for key in ("a", "b", "c")]
            first = [dict(doc, ok=(doc["doc_id"] == "a")) for doc in docs]
            merge_results(path, docs, first)
            updated = [dict(docs[0], ok=False), dict(docs[1], ok=True)]
            self.assertEqual(merge_results(path, docs[:2], updated), [first[0], updated[1]])
            restored = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(restored, [first[0], updated[1], first[2]])
            original = path.read_bytes()
            with self.assertRaises(TypeError):
                merge_results(path, docs[2:], [dict(docs[2], ok=True, error=object())])
            self.assertEqual(original, path.read_bytes())

    def test_concurrent_merges_preserve_disjoint_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "run.jsonl"
            def save(i):
                row = {"doc_id": str(i), "ok": True}
                merge_results(path, [row], [row])
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(save, range(24)))
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows), 24)
            self.assertEqual({row["doc_id"] for row in rows}, {str(i) for i in range(24)})

    def test_eight_standard_lines_do_not_hide_two_valid_answers(self):
        raw = "\n".join(f"{i}: first" for i in range(1, 9)) + ", 9: ninth\n10 tenth"
        self.assertEqual(runner.parse_cloze_output(raw), {**dict.fromkeys(range(1, 9), "first"), 9: "ninth", 10: "tenth"})

    def test_reasoning_counts_and_visible_content_are_independent(self):
        answers = ["word"] * 10
        lines = "\n".join(f"{i}: word" for i in range(1, 11))
        doc = dict(doc_id="item", domain="code", masked_text="blank", answers=answers)
        for reported, preamble, reasoning, ok in [
            (None, "", "", True), (0, "</think>", "", True), (1, "", "", False),
            (0, "<think>working</think>", "", False), (0, "", "working", False),
        ]:
            with self.subTest(reported=reported, preamble=preamble, reasoning=reasoning):
                usage = {} if reported is None else {"completion_tokens_details": {"reasoning_tokens": reported}}
                msg = {"content": preamble + "\n" + lines, "reasoning": reasoning}
                payload = json.dumps({"choices": [{"message": msg}], "usage": usage}).encode()
                with patch("urllib.request.urlopen", return_value=io.BytesIO(payload)):
                    row = runner._call_openrouter_one("", "model", None, 100, doc)
                self.assertEqual(row["ok"], ok)
                self.assertEqual(row["raw_r_tok"], reported)


class ScoringTests(unittest.TestCase):
    def test_ties_do_not_depend_on_anchor_order(self):
        x, y = np.array([1, 2, 3]), np.array([0.5, 0.5, 0.8])
        for order in ([0, 1, 2], [1, 0, 2]):
            self.assertAlmostEqual(spearman(x[order], y[order]), np.sqrt(3) / 2)
        self.assertTrue(np.isnan(spearman(x, np.ones(3))))

    def test_ranking_requires_full_permutation_and_clean_telemetry(self):
        row = {"ok": True, "raw": "A, B, C, D, E, F, G, H", "r_tok": 0}
        self.assertTrue(is_strict_ranking(row))
        for change in ({"r_tok": 1}, {"cot_leak": True}, {"raw": row["raw"] + " " * 40 + "explanation"}):
            self.assertFalse(is_strict_ranking({**row, **change}))

    def test_nce_rejects_empty_training_folds_and_invalid_ranks(self):
        for docs, rank, folds in [([1] * 5, 1, 5), (range(5), 1, 1),
                                  (range(5), 0, 2), (range(5), 2.5, 2)]:
            rows = [dict(ok=True, doc_id=i, gold_rank=rank) for i in docs]
            with self.subTest(docs=docs, rank=rank, folds=folds), self.assertRaises(ValueError):
                score_rank_nce_cv(rows, k_candidates=8, mean_chunk_bytes=10,
                                  q_chunk_bpb=1, q_doc_bpb=1, n_folds=folds, n_boot=2)

    def test_candidate_suffixes_survive_context_truncation(self):
        prefix = [1, 2, 3, 4, 5]
        candidates = [[1, 2, 3, 4, 7], [1, 2, 3, 4, 8, 9, 10]]
        trimmed, start = fit_candidate_context(prefix, candidates, 5)
        self.assertEqual([seq[:start] for seq in trimmed], [[3, 4], [3, 4]])
        self.assertEqual([seq[start:] for seq in trimmed], [[7], [8, 9, 10]])
        with self.assertRaises(ValueError):
            fit_candidate_context(prefix, candidates, 3)

    def test_exact_loss_requires_matching_token_and_logprob(self):
        with self.assertRaises(KeyError):
            sum_vllm_window_nll([None, {9: -0.1}], [1, 8], 1)
        self.assertEqual(sum_vllm_window_nll([None, {8: {"logprob": -2.0}}], [1, 8], 1), 2.0)
        with self.assertRaises(ValueError):
            exact_conditional_logprob_tinker([1], None, [1, 2, 3], [None, -0.5])
