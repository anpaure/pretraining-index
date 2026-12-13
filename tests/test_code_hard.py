"""Offline regression tests for the Code-Hard collection and replay tools."""

import asyncio
import hashlib
import io
import json
import math
import os
import runpy
import sys
import unittest
import urllib.error
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from anpi_v2 import build_code_hard as bank
from anpi_v2 import run_code_hard_openai as direct
from anpi_v2 import run_code_hard_openrouter as router
from anpi_v2 import run_code_hard_tinker as whitebox
from anpi_v2 import run_code_hard_wave2 as wave

ANSWERS = [f"word_{i}" for i in range(1, 11)]
RAW = "\n".join(f"{i}: {w}" for i, w in enumerate(ANSWERS, 1))
DOC = {"doc_id": "doc", "masked_text": "___1___", "answers": ANSWERS}
OK = {"doc_id": "doc", "ok": True, "n_correct": 10, "r_tok": 0, "cost": 0.01}
FAIL = {"doc_id": "retry", "ok": False, "cost": 0.02}


def response(**data):
    return io.BytesIO(json.dumps(data).encode())


def chat(text=RAW):
    return response(
        choices=[{"message": {"content": text}}],
        usage={"cost": 0.01, "completion_tokens_details": {"reasoning_tokens": 0}},
    )


def error(code):
    return urllib.error.HTTPError("https://example.org", code, "", {}, io.BytesIO(b"effort"))


def log_rows(p, rows):
    p.write_text("\n" + "".join(json.dumps(r) + "\n" for r in rows))


class Offline(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(sys, "argv", ["offline"]))
        self.enterContext(patch("time.sleep"))
        self.http = self.enterContext(patch("urllib.request.urlopen", side_effect=AssertionError("offline")))
        self.sdk = Mock()
        self.enterContext(patch.dict(sys.modules, {"tinker": self.sdk}))

    def test_cli_requires_explicit_provider_configuration(self):
        for mod in [bank, direct, router, wave, whitebox]:
            with (
                self.subTest(mod=mod.__name__),
                patch.object(sys, "path", [p for p in sys.path if p != str(mod.ROOT)]),
                self.assertRaisesRegex((RuntimeError, SystemExit), "API_KEY"),
            ):
                runpy.run_path(mod.__file__, run_name="__main__")
        self.http.assert_not_called()

    def test_openai_modes_and_retries(self):
        self.assertEqual(direct.parse_10(RAW + "\n1: duplicate\n0: ignored\nnoise"), ANSWERS)
        self.assertIsNone(direct.parse_10("1: short"))
        self.http.side_effect = [error(400), error(429), TimeoutError(), chat("bad"), chat()]
        row = direct.call_one("dummy", "model", "chat5", DOC)
        self.assertEqual((row["n_correct"], row["effort_used"]), (10, "minimal"))
        self.assertEqual(json.loads(self.http.call_args.args[0].data)["reasoning_effort"], "minimal")
        self.http.side_effect = [
            response(output=[{"content": [{}, {"text": RAW}]}]),
            response(output_text=RAW),
            chat(),
        ]
        for mode in ["responses", "responses", "chat4"]:
            self.assertEqual(direct.call_one("dummy", "model", mode, DOC)["preds"], ANSWERS)
        self.assertEqual(json.loads(self.http.call_args.args[0].data)["temperature"], 0)
        self.http.side_effect = [chat("") for _ in range(6)]
        self.assertFalse(direct.call_one("dummy", "model", "chat4", DOC)["ok"])

    def test_openrouter_cost_and_failure_policy(self):
        for fn in [router.call_or, wave.call_std]:
            self.http.side_effect = [error(429), TimeoutError(), chat("bad"), chat()]
            row = fn("dummy", "model", {"effort": "none"}, 128, DOC)
            self.assertEqual((row["n_correct"], row["cost"]), (10, 0.02))
            self.assertEqual(json.loads(self.http.call_args.args[0].data)["reasoning"], {"effort": "none"})
            self.http.side_effect = [error(400) for _ in range(5)]
            self.assertIn("HTTP 400", fn("dummy", "model", None, 128, DOC)["error"])
            self.assertNotIn("reasoning", json.loads(self.http.call_args.args[0].data))
        self.http.side_effect = TimeoutError("unavailable")
        self.assertEqual(wave.call_std("dummy", "model", None, 128, DOC)["error"], "unavailable")
        with patch.object(wave, "_special_request", return_value=("https://example.org", {})):
            self.http.side_effect = [TimeoutError(), chat("bad"), chat(), response(choices=[{"text": RAW}])]
            for mode in ["stepfun_real_shots", "other"]:
                self.assertEqual(wave.call_spec("dummy", "model", mode, DOC)["preds"], ANSWERS)
            self.http.side_effect = TimeoutError()
            self.assertFalse(wave.call_spec("dummy", "model", "other", DOC)["ok"])

    def test_resume_preserves_extra_ids_retries_failures_and_skips_completed(self):
        for mod, attr in [(direct, "call_one"), (router, "call_or")]:

            def collect(docs, mod=mod):
                if mod is direct:
                    return direct.run_model("dummy", "x/y", "y", "chat4", docs, 1)
                return router.run_one_model("dummy", "x/y", "y", None, 160, 1, docs)[0]

            p = self.tmp / "x__y.jsonl"
            p.unlink(missing_ok=True)
            with (
                patch.object(mod, "TRACE_DIR", self.tmp),
                patch.object(mod, attr, side_effect=[OK, FAIL]) as api,
            ):
                self.assertEqual(collect([DOC]), [OK])
                log_rows(p, [OK, dict(OK, doc_id="old"), FAIL])
                self.assertEqual(collect([DOC, FAIL]), [OK])
                self.assertEqual(collect([DOC]), [OK])
                self.assertEqual(api.call_count, 2)
                self.assertIn('"old"', p.read_text())

    def test_wave_resumes_in_manifest_order(self):
        os.environ["OPENROUTER_API_KEY"] = "dummy"
        docs = [dict(OK, doc_id=str(i)) for i in range(82)]
        extra = dict(OK, doc_id="old")
        manifest = self.tmp / "bench"
        manifest.write_text(json.dumps({"docs": docs}))
        with (
            patch.object(wave, "BENCH_PATH", manifest),
            patch.object(wave, "TRACE_DIR", self.tmp),
            patch.object(wave, "STANDARD_MODELS", [("a", "A", None, 100, 1)]),
            patch.object(wave, "SPECIAL_TOPUP", [("b", "B", "mode", 1)]),
            patch.object(wave, "call_std", side_effect=[docs[-2], FAIL, docs[-1]]) as std,
            patch.object(wave, "call_spec", side_effect=[docs[-2], FAIL, docs[-1]]) as spec,
        ):
            for name in ["a", "b"]:
                path = self.tmp / f"{name}.jsonl"
                self.assertEqual(wave.load_done(path, set()), ({}, []))
                log_rows(path, [extra, FAIL] + docs[:-2][::-1])
            wave.main()
            wave.main()
            wave.main()
            for name, fn in [("a", std), ("b", spec)]:
                self.assertEqual(fn.call_count, 3)
                rows = (self.tmp / f"{name}.jsonl").read_text().splitlines()
                self.assertEqual(list(map(json.loads, rows)), docs + [extra])

    def test_direct_and_router_validation(self):
        os.environ.update(OPENAI_API_KEY="dummy", OPENROUTER_API_KEY="dummy")
        manifest = self.tmp / "bench"
        manifest.write_text(json.dumps({"docs": [DOC] * 100}))
        rows = [[dict(OK, n_correct=i)] * 100 for i in range(1, 9)]
        with (
            patch.object(direct, "BENCH_PATH", manifest),
            patch.object(direct, "run_model", side_effect=rows + [[]] * len(direct.OPENAI_LADDER)),
        ):
            direct.main()
            sys.argv += ["--models", direct.OPENAI_LADDER[0][0]]
            direct.main()
        self.assertIn("LOO MAE", self.output.getvalue())
        specs = [
            (f"{lab}{i}", str(i), lab, None, 160, 1, 0.9 - i * 0.01)
            for lab in ["Anthropic", "OpenAI", "Google", "Other"]
            for i in range(5)
        ]
        with (
            patch.object(router, "BENCH_PATH", manifest),
            patch.object(router, "TRACE_DIR", self.tmp),
            patch.object(router, "ROOT", self.tmp),
            patch.object(router, "OR_SPECS", specs),
            patch.object(
                router, "run_one_model", side_effect=[(r, 0) for r in rows[:5] * 4] + [([], 0)] * 20
            ),
        ):
            log_rows(self.tmp / "gpt-4.1.jsonl", rows[1])
            tinker = self.tmp / "runs/anpi_code_hard_tinker/gpt-oss-120b.json"
            tinker.parent.mkdir(parents=True)
            tinker.write_text('{"acc":0.2}')
            router.main()
            tinker.unlink()
            router.main()
        self.assertIn("OpenAI-7", self.output.getvalue())
        self.assertIn("Spearman", self.output.getvalue())
        self.assertIn("Gemini", self.output.getvalue())

    def test_tinker_templates(self):
        self.assertEqual(whitebox.unmask_doc(DOC), "word_1")
        for mid, start, suffix, stop in [
            ("kimi-k3", "", "", "<|close|>"),
            ("glm-5.3", "<think>", "</think>\n", "<|user|>"),
            ("glm-5.3", "", "", "<|user|>"),
            ("inkling", "", "<|content_text|>", "<|end_message|>"),
            ("inkling", "<|message_model|>", "<|content_text|>", "<|end_message|>"),
            ("gpt-oss", "", "<|message|>", "<|return|>"),
            ("deepseek", "", "", "<｜end▁of▁sentence｜>"),
            ("other", "", "", "<|im_end|>"),
        ]:
            tok = Mock()
            tok.apply_chat_template.return_value = start
            prompt = whitebox.render_zero_cot_cloze(tok, mid, "prompt")
            self.assertTrue(prompt.endswith(suffix))
            self.assertEqual(whitebox.stop_seqs_for(mid)[0], stop)
            if mid == "inkling":
                self.assertEqual(prompt.count("<|message_model|>"), 1)

    def test_tinker_byte_denominator_cache_and_failed_attempts(self):
        preset, label = whitebox.MODELS[0]
        service, client, tok = Mock(), Mock(), Mock()
        service.create_sampling_client = AsyncMock(side_effect=[TimeoutError(), client, client])
        client.get_tokenizer.return_value = tok
        tok.apply_chat_template.return_value = "prompt"
        tok.encode.side_effect = lambda s, **kw: [1] if s == "short" else list(range(9))
        tok.decode.side_effect = lambda ids, **kw: "é" * 8 if len(ids) == 8 else ids[0]
        client.compute_logprobs = AsyncMock(return_value=[None] + [-math.log(2)] * 8)
        client.sample_async = AsyncMock(
            side_effect=[
                SimpleNamespace(sequences=[SimpleNamespace(tokens=[r])]) for r in ["unparseable", RAW]
            ]
        )

        def run():
            return asyncio.run(whitebox.eval_one_model(service, preset, label, [DOC], ["valid", "short"]))

        with patch.object(whitebox, "OUT_DIR", self.tmp), patch("asyncio.sleep", new_callable=AsyncMock):
            self.assertIsNone(run())
            row = run()
            self.assertEqual((row["bpb"], row["acc"], row["n_bpb_docs"]), (0.5, 1.0, 1))
            self.assertEqual(run(), row)
            (self.tmp / f"{preset}.json").unlink()
            client.compute_logprobs.side_effect = client.sample_async.side_effect = TimeoutError()
            failed = run()
            self.assertEqual((failed["n_ok"], failed["n_bpb_docs"]), (0, 0))

    def test_tinker_summary(self):
        os.environ["TINKER_API_KEY"] = "dummy"
        manifest = self.tmp / "bench"
        manifest.write_text(json.dumps({"docs": [DOC]}))
        rows = [
            {"n_ok": 100, "acc": i / 10, "bpb": (1 - i / 10) ** 0.2, "label": str(i)} for i in range(1, 6)
        ]
        with (
            patch.object(whitebox, "BENCH_PATH", manifest),
            patch.object(
                whitebox,
                "eval_one_model",
                new=AsyncMock(side_effect=rows + [None] * (2 * len(whitebox.MODELS))),
            ),
        ):
            asyncio.run(whitebox.main())
            asyncio.run(whitebox.main())
        self.assertIn("LOO MAE = 0.00%", self.output.getvalue())

    def test_patch_block_boundaries_and_mask_selection(self):
        lines = "+obj.read_custom_field(index_value, previous_result, coords, 100);\n" * 12
        patch_text = (
            "diff --git a/readme b/readme.md\n"
            + lines
            + "diff --git a/test.py b/test.py\n"
            + lines
            + "diff --git a/ok.py b/ok.py\n--- a/ok.py\n+++ b/ok.py\n@@ hunk\n+short\n@@ next\n"
            + ("+" + "y" * 60 + "\n") * 12
            + " context\n+discard\n context\n"
            + lines
        )
        self.assertEqual(
            bank.extract_added_blocks_relaxed(patch_text), [("ok.py", lines.replace("+", "").strip())]
        )
        txt = (
            "boundary_item repeated repeated " + " " * 40 + "\n// ignored\n"
            "abc qxz                .fetch_data                      camelCase\n" + " " * 24
        )
        spans = bank.extract_candidate_blanks(txt)
        self.assertEqual([s[2] for s in spans], ["abc", "fetch_data", "camelCase"])
        self.assertIn(".___1___", bank.mask_text(txt, bank.extract_candidate_blanks(txt, 1)))
        self.http.side_effect = [TimeoutError(), chat("bad"), chat("11: ignore\nnoise\n" + RAW)]
        self.assertEqual(bank.call_openai_cloze("dummy", "model", "sample", 10), ANSWERS)
        self.http.side_effect = TimeoutError()
        self.assertIsNone(bank.call_openai_cloze("dummy", "model", "sample", 10))

    def test_bank_reuse_deduplication_and_filter(self):
        os.environ["OPENAI_API_KEY"] = "dummy"
        for name in ["runs", "data"]:
            (self.tmp / name).mkdir()
        for attr, path in [
            ("ROOT", self.tmp),
            ("OLD_BENCH", self.tmp / "old"),
            ("CORPUS_OUT", self.tmp / "corpus"),
            ("BENCH_OUT", self.tmp / "bench"),
        ]:
            self.enterContext(patch.object(bank, attr, path))
        (self.tmp / "runs/anpi_v2_cloze_500.json").write_text(
            json.dumps({"docs": [{"domain": "code", "url": "v2"}]})
        )
        source = self.tmp / "data/anpaure_v1_corpus_1000.jsonl"

        def doc(i):
            return {"domain": "code", "url": str(i), "doc_id": f"doc{i}", "text": f"sample{i}"}

        old_id = "codehard_dec_" + hashlib.sha1(f"demo:{1:040x}:a.py".encode()).hexdigest()[:12]
        old = [
            {"doc_id": old_id, "ext": ".py", "url": f"https://github.com/demo/commit/{0:040x}"},
            {"doc_id": "codehard_raw_removed"},
        ]
        bank.OLD_BENCH.write_text(json.dumps({"docs": old}))
        log_rows(source, [doc("v2"), doc(0)] + [doc(i) for i in range(6)])

        def fetch(url, **kwargs):
            if "bad" in url or url.endswith(f"{2:040x}.patch"):
                raise TimeoutError()
            if url.endswith(".atom"):
                entries = "".join(
                    f'<entry><updated>2026-12-01</updated><link href="/commit/{i:040x}"/></entry>'
                    for i in range(60)
                )
                return (
                    '<feed xmlns="http://www.w3.org/2005/Atom"><entry/><entry><updated>2026-12-01</updated>'
                    "</entry>" + entries + "</feed>"
                )
            return url

        def blocks(url):
            return [("a.py", url), ("b.py", url)]

        def candidates(txt, **kwargs):
            if not txt.startswith("sample"):
                return []
            return [(i, i + 1, f"word_{i}") for i in range(12)]

        def predict(key, model, masked, n):
            if masked == "sample0":
                return None
            misses = {"sample1": 9, "sample2": 10}.get(masked, 12)
            return ["miss" if i < misses else f"word_{i}" for i in range(n)]

        def masked_text(txt, spans):
            if len(spans) == 10 and txt == "sample3":
                return "word_0"
            return txt

        for attr, value in [
            ("ALL_REPOS", [("bad", "branch"), ("demo", "branch")]),
            ("http_get", fetch),
            ("extract_added_blocks_relaxed", blocks),
            ("extract_candidate_blanks", candidates),
            ("mask_text", masked_text),
            ("call_openai_cloze", predict),
        ]:
            self.enterContext(patch.object(bank, attr, value))
        with patch.object(bank.random.Random, "shuffle", return_value=None):
            bank.main()
        result = json.loads(bank.BENCH_OUT.read_text())
        self.assertEqual(
            [r["doc_id"] for r in result["docs"]], [old_id] + [f"codehard_nov_doc{i}" for i in (2, 4, 5)]
        )
        self.assertEqual(result["total_blanks"], 40)
        self.assertEqual(len(bank.CORPUS_OUT.read_text().splitlines()), 26)
        # A full local corpus hits both upper bounds without fetching patches.
        bank.OLD_BENCH.unlink()
        log_rows(source, [doc(i) for i in range(340)])
        bank.main()
        self.assertEqual(json.loads(bank.BENCH_OUT.read_text())["n_docs"], 220)
