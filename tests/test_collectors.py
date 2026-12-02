"""Offline collection contracts. Only the HTTP transport, SDK and tokenizer are faked."""

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from urllib.error import HTTPError

from anpi_v2 import build_cloze_v2 as bank
from anpi_v2 import (
    run_cloze_v2 as regular,
    run_cloze_v2_special as special,
    trace_store,
)


def response(choice, tokens=0):
    return io.BytesIO(
        json.dumps(
            {
                "choices": [choice],
                "usage": {"completion_tokens_details": {"reasoning_tokens": tokens}},
            }
        ).encode()
    )


@contextmanager
def sdk(client, tokenizer):
    service = SimpleNamespace(create_sampling_client=AsyncMock(return_value=client))
    types = SimpleNamespace(
        ModelInput=SimpleNamespace(from_ints=tuple), SamplingParams=lambda **kw: kw
    )
    modules = {
        "tinker": SimpleNamespace(types=types, ServiceClient=lambda: service),
        "transformers": SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **kw: tokenizer)
        ),
    }
    with (
        patch.dict(sys.modules, modules),
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        yield


class CollectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = json.loads(regular.BENCH_PATH.read_text())["docs"][:2]
        cls.doc = cls.docs[0]
        cls.raw = "\n".join(f"{i}: {w}" for i, w in enumerate(cls.doc["answers"], 1))

    def test_all_special_modes_serialize_and_score(self):
        for mid, _, mode, _ in special.SPECIAL_SPECS:
            with self.subTest(mode=mode):
                body_url, request = special._special_request(mid, mode, self.doc, 0)
                self.assertEqual(request["model"], mid)
                if "prompt" in request:
                    self.assertTrue(body_url.endswith("/completions"))
                    choice = {"text": self.raw}
                else:
                    self.assertTrue(body_url.endswith("/chat/completions"))
                    raw = self.raw
                    if "response_format" in request:
                        raw = json.dumps(
                            {f"b{i}": w for i, w in enumerate(self.doc["answers"], 1)}
                        )
                    if mode == "prefill_1_minimal":
                        raw = raw.removeprefix("1: ")
                    choice = {"message": {"content": raw}}
                tokens = {"stepfun_real_shots": 1, "muse_16shot_vertex": 10}.get(
                    mode, 0
                )
                with patch(
                    "urllib.request.urlopen", return_value=response(choice, tokens)
                ):
                    result = special._call_special_one("", mid, mode, self.doc)
                self.assertTrue(result["ok"])
                self.assertEqual(result["raw_r_tok"], tokens)
                self.assertEqual(result["preds"], self.doc["answers"])
        _, prefilled = special._special_request(
            "model", "crusoe_minimal_ladder", self.doc, 1
        )
        self.assertEqual(prefilled["messages"][-1]["role"], "assistant")
        _, warmer = special._special_request(
            "model", "crusoe_minimal_ladder", self.doc, 2
        )
        self.assertEqual(warmer["seed"], 2)
        with self.assertRaisesRegex(ValueError, "Unknown mode"):
            special._special_request("model", "undefined", self.doc, 0)

    def test_special_retries_and_rejection(self):
        choice = {"message": {"content": self.raw}}
        http = HTTPError("https://example.invalid", 429, "retry", {}, None)
        attempts = [http, OSError("offline"), response(choice, 100), response(choice)]
        with patch("urllib.request.urlopen", side_effect=attempts), patch("time.sleep"):
            result = special._call_special_one(
                "", "model", "json_schema_minimal", self.doc
            )
        self.assertEqual(result["preds"], self.doc["answers"])
        for mode in ("stepfun_real_shots", "muse_16shot_vertex"):
            with (
                patch(
                    "urllib.request.urlopen",
                    side_effect=lambda *a, **k: response(choice, 40),
                ),
                patch("time.sleep"),
            ):
                result = special._call_special_one("", "model", mode, self.doc)
            self.assertFalse(result["ok"])
            self.assertIn("r_tok=40", result["err"])

    def test_online_entry_points_resume_the_same_trace(self):
        spec = ("test/m", "Example", {"enabled": False}, 160, 1)
        with (
            tempfile.TemporaryDirectory() as tmp,
            redirect_stdout(io.StringIO()),
            patch("time.sleep"),
        ):
            with (
                patch.object(regular, "TRACE_DIR", Path(tmp)),
                patch("urllib.request.urlopen", side_effect=OSError("offline")),
            ):
                self.assertEqual(
                    regular.run_openrouter_model(spec, [self.doc], "")["n_ok"], 0
                )
            with (
                patch.object(special, "TRACE_DIR", Path(tmp)),
                patch(
                    "urllib.request.urlopen", return_value=response({"text": self.raw})
                ),
            ):
                self.assertEqual(
                    special.run_special_model(
                        ("test/m", "Example", "step_bot_comp", 1), [self.doc], ""
                    )["acc_ci"],
                    1,
                )
            with (
                patch.object(regular, "TRACE_DIR", Path(tmp)),
                patch(
                    "urllib.request.urlopen", side_effect=AssertionError("cache miss")
                ),
            ):
                self.assertEqual(
                    regular.run_openrouter_model(spec, [self.doc], "")["n_ok"], 1
                )

    def test_provider_clis_require_keys_and_select_a_panel(self):
        for module, args, key in [
            (
                regular,
                ["--provider", "openrouter", "--limit", "1"],
                "OPENROUTER_API_KEY",
            ),
            (regular, ["--provider", "tinker"], "TINKER_API_KEY"),
            (special, [], "OPENROUTER_API_KEY"),
        ]:
            with (
                self.subTest(args=args),
                patch.object(sys, "argv", ["runner", *args, "--only", "exclude-all"]),
                redirect_stdout(io.StringIO()),
            ):
                with (
                    patch.dict(os.environ, {key: ""}),
                    self.assertRaisesRegex(SystemExit, key),
                ):
                    module.main()
                with patch.dict(os.environ, {key: "placeholder"}):
                    module.main()

    def test_tinker_retry_stop_and_templates(self):
        tok = Mock()
        tok.apply_chat_template.return_value = "<think>"
        for mid, suffix in [
            ("kimi", "<think>"),
            ("glm-5.3", "</think>\n"),
            ("inkling", "<|content_text|>"),
            ("gpt-oss", "<|channel|>final<|message|>"),
            ("other", "<think>"),
        ]:
            self.assertTrue(
                regular._render_tinker_chat(tok, mid, "prompt").endswith(suffix)
            )
        tok.encode.return_value = [1, 2]
        tok.decode.return_value = self.raw + "<|end|>ignored"
        output = SimpleNamespace(sequences=[SimpleNamespace(tokens=[1])])
        cli = SimpleNamespace(sample=AsyncMock(side_effect=[OSError(), output]))
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(regular, "TRACE_DIR", Path(tmp)),
            sdk(cli, tok),
            redirect_stdout(io.StringIO()),
        ):
            spec = ("gpt-oss-20b", "Test", "test/tk")
            first = asyncio.run(regular.run_tinker_model(spec, [self.doc]))
            self.assertEqual(first["acc_ci"], 1)
            cli.sample.side_effect = OSError("unavailable")
            second = asyncio.run(regular.run_tinker_model(spec, self.docs))
            self.assertEqual(second["n_ok"], 1)
            self.assertEqual(cli.sample.await_count, 6)

    def test_duplicate_slots_and_already_closed_templates(self):
        parsed = regular.parse_cloze_output(
            "1: first\n1: duplicate\n12 bad\n1 duplicate\n2 second", 3
        )
        self.assertEqual(parsed, {1: "first", 2: "second"})
        tok = Mock()
        tok.apply_chat_template.return_value = "<|message_model|>"
        self.assertEqual(
            regular._render_tinker_chat(tok, "inkling", "x"),
            "<|message_model|><|content_text|>",
        )
        tok.apply_chat_template.return_value = "closed"
        self.assertEqual(regular._render_tinker_chat(tok, "glm-5.3", "x"), "closed")

    def test_dispatches_unfiltered_catalogs(self):
        env = {"TINKER_API_KEY": "test", "OPENROUTER_API_KEY": "test"}
        with patch.dict(os.environ, env), redirect_stdout(io.StringIO()):
            for module, argv, spec_name, fn in [
                (
                    regular,
                    ["--provider", "openrouter"],
                    "OPENROUTER_SPECS",
                    "run_openrouter_model",
                ),
                (regular, ["--provider", "tinker"], "TINKER_SPECS", "run_tinker_model"),
                (special, [], "SPECIAL_SPECS", "run_special_model"),
            ]:
                one = getattr(module, spec_name)[:1]
                with (
                    patch.object(sys, "argv", ["runner", *argv]),
                    patch.object(module, spec_name, one),
                    patch.object(module, fn, return_value={"cost": 0}) as collector,
                ):
                    module.main()
                    self.assertEqual(collector.call_args.args[0], one[0])

    def test_duplicate_cached_failures_and_unwritable_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            path.write_text('{"doc_id":"a","ok":true}\n{"doc_id":"a","ok":false}\n')
            self.assertTrue(trace_store.load_existing_ok(path)["a"]["ok"])
            with (
                patch.object(
                    trace_store, "NamedTemporaryFile", side_effect=PermissionError
                ),
                self.assertRaises(PermissionError),
            ):
                trace_store.merge_results(
                    path, [{"doc_id": "b"}], [{"doc_id": "b", "ok": True}]
                )
            self.assertEqual(list(trace_store.load_existing_ok(path)), ["a"])

    def test_windows_lock_uses_one_stable_byte(self):
        locking = Mock()
        crt = SimpleNamespace(locking=locking, LK_LOCK=1, LK_UNLCK=2)
        windows = Mock(wraps=os)
        windows.name = "nt"
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(trace_store, "os", windows),
            patch.dict(sys.modules, {"msvcrt": crt}),
        ):
            with trace_store._write_lock(Path(tmp) / "run.jsonl"):
                pass
        self.assertEqual(
            [call.args[1:] for call in locking.call_args_list], [(1, 1), (2, 1)]
        )


class BankTests(unittest.TestCase):
    def test_bank_from_controlled_token_probabilities(self):
        # One token per word. Punctuation, uppercase prose, duplicate words and
        # candidates without measured logprobs all occur before ten eligible blanks.
        words = ["the", "repeated", "repeated", "GPU", "Title", "missing"] + [
            f"feature{i}" for i in range(150)
        ]
        text = " ".join(words)

        def tokenize(txt, **kwargs):
            matches = list(bank.WORD_RE.finditer(txt))
            mark = 1 if txt.startswith("broken") else 0
            ids = [mark] + [0] * (len(matches) - 1)
            offsets = [m.span() for m in matches]
            if txt.startswith("tiny"):
                return {"input_ids": [1], "offset_mapping": [(0, 1)]}
            return {"input_ids": ids, "offset_mapping": offsets}

        async def logprobs(ids):
            if ids[0]:
                raise OSError("try again")
            return [
                None if i in (0, 15) else (-20.0 if i == 16 else -5.0)
                for i in range(len(ids))
            ]

        docs = [dict(doc_id=d, domain=d, url=d, text=text) for d in bank.DOMAIN_CFG]
        docs += [
            dict(doc_id=w, domain="news", url=w, text=w + " " + text)
            for w in ("tiny", "broken")
        ]
        docs.append(
            dict(doc_id="shorter-copy", domain="news", url="news", text=text[:-1])
        )
        docs += [dict(doc_id="too-few", domain="code", url="few", text="repeat " * 300)]
        with (
            tempfile.TemporaryDirectory() as tmp,
            sdk(SimpleNamespace(compute_logprobs=logprobs), tokenize),
            patch.object(bank, "load_corpus_docs", return_value=docs),
            patch.object(bank, "OUT_BENCH", Path(tmp) / "bank.json"),
            redirect_stdout(io.StringIO()),
        ):
            with (
                patch.dict(os.environ, {"TINKER_API_KEY": ""}),
                self.assertRaisesRegex(RuntimeError, "TINKER_API_KEY"),
            ):
                asyncio.run(bank.build_bench())
            with patch.dict(os.environ, {"TINKER_API_KEY": "placeholder"}):
                asyncio.run(bank.build_bench())
            out = json.loads(bank.OUT_BENCH.read_text())
        self.assertEqual(out["domain_counts"], dict.fromkeys(bank.DOMAIN_CFG, 1))
        for doc in out["docs"]:
            self.assertEqual(doc["surprisal_9b"], [5] * 10)
            self.assertIn("___10___", doc["masked_text"])
