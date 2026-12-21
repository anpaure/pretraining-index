"""Release-level tests of archived evidence, public outputs and the command line."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from tests.release_parity import check_release

from anpi_v2 import (
    ROOT,
    __main__ as cli,
    analyze_v2,
    audit_v2,
    build_v2_page,
    build_writeup,
)
from anpi_v2 import evidence, writeup_numbers


class ReleaseTests(unittest.TestCase):
    def test_build_from_the_banks_then_independently_replay(self):
        # All six derived products start absent. Each stage reads the previous stage's output.
        outputs = {
            analyze_v2.OUT_SUMMARY: [
                (analyze_v2, "OUT_SUMMARY"),
                (build_v2_page, "V2_SUMMARY_PATH"),
                (writeup_numbers, "V2_SUMMARY_PATH"),
            ],
            build_v2_page.OUT_JSON: [
                (build_v2_page, "OUT_JSON"),
                (writeup_numbers, "CAL_PATH"),
                (build_writeup, "CAL_PATH"),
                (audit_v2, "CAL_PATH"),
            ],
            writeup_numbers.OUT_PATH: [
                (writeup_numbers, "OUT_PATH"),
                (build_writeup, "NUM_PATH"),
            ],
            build_v2_page.OUT_HTML: [
                (build_v2_page, "OUT_HTML"),
                (audit_v2, "HTML_PATH"),
            ],
            build_writeup.OUT_MD: [(build_writeup, "OUT_MD")],
            build_writeup.OUT_HTML: [(build_writeup, "OUT_HTML")],
        }
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp, ExitStack() as stack:
            for published, bindings in outputs.items():
                for module, key in bindings:
                    stack.enter_context(
                        patch.object(module, key, Path(tmp) / published.name)
                    )
            log = stack.enter_context(redirect_stdout(io.StringIO()))
            cli.main(["build"])
            first = {p: (Path(tmp) / p.name).read_bytes() for p in outputs}
            for p, artifact in first.items():
                with self.subTest(published=p.name):
                    check_release(p, artifact, p.read_bytes())
            cli.main(["build"])
            for p, artifact in first.items():
                self.assertEqual((Path(tmp) / p.name).read_bytes(), artifact, p.name)
            cli.main(["audit"])
            self.assertIn("AUDIT SUMMARY: fails=0", log.getvalue())

    def test_cross_platform_check_allows_only_float_roundoff(self):
        old = b'{"fit":0.42229984487320077,"rank":2,"model":"Gemini 3.1"}'
        new = old.replace(b"0.42229984487320077", b"0.4222998448732009")
        check_release(Path("fit.json"), new, old)
        page = b"<script>\nconst DATA = " + old + b";\n</script>\n"
        check_release(Path("v2.html"), page.replace(old, new), page)
        changes = (
            (Path("fit.json"), old, old.replace(b"0.4222", b"0.4223")),
            (Path("fit.json"), old, old.replace(b'":2', b'":3')),
            (Path("fit.json"), old, old.replace(b"3.1", b"3.100000000000001")),
            (Path("fit.json"), old, old.replace(b",", b", ")),
            (Path("v2.html"), page, page.replace(b"<script>", b"<div>")),
            (Path("writeup.md"), b"2.000000000000001", b"2.0"),
        )
        for path, original, changed in changes:
            with self.subTest(path=path, changed=changed), self.assertRaises(AssertionError):
                check_release(path, changed, original)

    def test_historical_paths_and_streaming(self):
        self.assertEqual(evidence.archive(Path(".")), Path(str(Path.cwd()) + ".zip"))
        runs = ROOT / "runs"
        old = runs / "live_gpt41.jsonl"
        member = runs / "protocol_a" / old.name
        self.assertEqual(evidence.historical_input(old), member)
        missing = runs / "never-collected.jsonl"
        self.assertEqual(evidence.historical_input(missing), missing)
        with tempfile.TemporaryDirectory() as tmp:
            loose = Path(tmp) / old.name
            self.assertEqual(evidence.historical_input(loose), loose)
            evidence.materialize(loose, source=member)
            with evidence.open_text(loose) as a, evidence.open_text(member) as b:
                self.assertEqual(a.read(), b.read())

    def test_collection_roundtrip_and_local_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "traces"
            folder.mkdir()
            a, b = folder / "a.jsonl", folder / "b.json"
            a.write_bytes(b'{"ok":true}\n\n')
            b.write_bytes(b'{"id":2}')
            cli.main(["pack", str(folder)])
            packed = evidence.archive(folder)
            snapshot = packed.read_bytes()
            for path in (a, b):
                path.unlink()
            folder.rmdir()
            self.assertEqual(evidence.files(folder, "*.jsonl"), [a])
            self.assertTrue(evidence.exists(b))
            self.assertEqual(evidence.rows(a), [{"ok": True}])
            cli.main(["pack", str(folder)])
            self.assertEqual(packed.read_bytes(), snapshot)
            cli.main(["unpack", str(folder)])
            self.assertEqual(b.read_bytes(), b'{"id":2}')
            a.write_text('{"ok":false}')
            cli.main(["unpack", str(folder)])
            self.assertEqual(evidence.rows(a), [{"ok": False}])
            cli.main(["pack", str(folder)])
            a.unlink()
            self.assertEqual(evidence.rows(a), [{"ok": False}])
            # A simultaneous exporter wins the create-if-absent race.
            with patch("os.link", side_effect=FileExistsError):
                evidence.materialize(a)
            with self.assertRaises(FileNotFoundError):
                evidence.read_bytes(folder / "absent")
            with self.assertRaises(ValueError):
                evidence.pack(Path(tmp) / "empty")
            with ZipFile(packed, "w") as z:
                z.writestr("../bad", "x")
            with self.assertRaises(ValueError):
                evidence.files(folder)


class ValidationTests(unittest.TestCase):
    def test_rejects_duplicate_documents_and_missing_domains(self):
        from anpi_v2.cloze_scoring import score_rows

        rows = evidence.rows(analyze_v2.TRACE_DIR / "openai__gpt-4.1.jsonl")
        good = next(r for r in rows if r["ok"])
        with self.assertRaisesRegex(ValueError, "Invalid cloze trace"):
            score_rows([good, good])
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(analyze_v2, "TRACE_DIR", Path(tmp)),
        ):
            (Path(tmp) / "empty.jsonl").write_text('{"ok":false}\n')
            self.assertEqual(analyze_v2.load_traces(), {})
            (Path(tmp) / "single.jsonl").write_text(json.dumps(good))
            with self.assertRaisesRegex(ValueError, "missing an entire cloze domain"):
                analyze_v2.load_traces()

    def test_empty_panel_single_cluster_and_missing_member(self):
        from anpi_v2.cloze_scoring import Score, clustered_se

        self.assertEqual(clustered_se([Score("news", "only-url", 10, 8, 8)]), 0)
        with (
            tempfile.TemporaryDirectory(dir=ROOT) as tmp,
            redirect_stdout(io.StringIO()),
        ):
            tmp = Path(tmp)
            with (
                patch.object(analyze_v2, "TRACE_DIR", tmp),
                patch.object(analyze_v2, "OUT_SUMMARY", tmp / "result.json"),
            ):
                analyze_v2.main()
                self.assertEqual(
                    json.loads(analyze_v2.OUT_SUMMARY.read_text()),
                    {"n_models": 0, "oai_fit": None, "models": []},
                )
            with self.assertRaises(FileNotFoundError):
                evidence.read_bytes(tmp / "no-archive-or-file")

    def test_name_alias_and_missing_head_to_head(self):
        self.assertEqual(build_v2_page.compute_paired_h2h([]), [])
        data = json.loads(build_v2_page.V2_SUMMARY_PATH.read_bytes())
        model = next(m for m in data["models"] if m["name"] == "GPT-4.1")
        model["name"] += " Base"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "summary.json"
            path.write_text(json.dumps(data))
            with patch.object(build_v2_page, "V2_SUMMARY_PATH", path):
                rebuilt = build_v2_page.build_data()
        self.assertEqual(rebuilt, build_v2_page.build_data())

    def test_extrapolation_uses_each_predictors_anchor_range(self):
        models = json.loads(build_v2_page.OUT_JSON.read_text())["models"]
        anchors = [m for m in models if m["oai_exact"]]
        for axis, predictor in (("dual", "x_dual_t1"), ("cloze", "x_cloze"), ("v1", "x_v1")):
            lo, hi = min(m[predictor] for m in anchors), max(m[predictor] for m in anchors)
            for m in models:
                with self.subTest(axis=axis, model=m["name"]):
                    if m["oai_exact"]:
                        self.assertFalse(m[f"{axis}_oai_extrap"])
                    elif m[predictor] not in (lo, hi):
                        # A published predictor is rounded; a tie at its displayed
                        # boundary need not be a tie on the full-precision axis.
                        self.assertEqual(m[f"{axis}_oai_extrap"], not lo < m[predictor] < hi)
        carbon = next(m for m in models if m["name"] == "Gemini 4 Carbon")
        self.assertTrue(carbon["dual_oai_extrap"])
        self.assertGreater(carbon["dual_oai_est"], min(m["oai_pub"] for m in anchors))

    def test_anthropic_predictions_and_held_out_releases(self):
        import numpy as np
        from anpi_v2.calibration import OPENAI_LOSS, fit_shared_slope_wls, predict_shared_log

        data = json.loads(build_v2_page.OUT_JSON.read_text())
        ant = data["meta"]["anthropic"]
        models = {m["name"]: m for m in data["models"]}
        published = {name: m["ant_pub"] for name, m in models.items() if m["ant_pub"] is not None}
        self.assertEqual(published, build_v2_page.ANTHROPIC_LOSS)
        self.assertEqual(len(ant["holdouts"]), len(published))
        self.assertEqual({r["name"] for r in ant["holdouts"]}, set(published))
        oai_names = list(OPENAI_LOSS)
        self.assertEqual(len(data["meta"]["oai_holdouts"]), len(oai_names))

        ox = np.array([models[n]["x_dual"] for n in oai_names], float)
        oy = np.array([models[n]["oai_pub"] for n in oai_names], float)
        ant_names = list(build_v2_page.ANTHROPIC_LOSS)
        ax = np.array([models[n]["x_dual"] for n in ant_names], float)
        ay = np.array([published[n] for n in ant_names], float)
        sh = fit_shared_slope_wls({"openai": (ox, oy), "anthropic": (ax, ay)})
        lo, hi = min(ax), max(ax)
        self.assertEqual([s["key"] for s in data["meta"]["scales"]], ["openai", "anthropic"])
        for m in models.values():
            pred, _ = predict_shared_log(sh["ant"], m["x_dual"])
            # The archived axis is rounded to four decimal places.
            self.assertAlmostEqual(m["dual_ant_est"], pred, delta=0.00006)
            self.assertEqual(m["dual_ant_extrap"], not lo <= m["x_dual"] <= hi)
            self.assertLess(m["ant_interval"][0], m["dual_ant_est"])
            self.assertLess(m["dual_ant_est"], m["ant_interval"][1])
            self.assertEqual(m["scales"]["anthropic"]["interval"], m["ant_interval"])
        for i, r in enumerate(ant["holdouts"]):
            name = r["name"]
            keep = np.arange(len(ant_names)) != i
            fit = fit_shared_slope_wls({"openai": (ox, oy), "anthropic": (ax[keep], ay[keep])})["ant"]
            pred, interval = predict_shared_log(fit, float(ax[i]))
            for actual, expected in zip(r["interval"], interval, strict=True):
                self.assertAlmostEqual(actual, expected, delta=0.00015)
            self.assertEqual(r["measured"], published[name])
            self.assertAlmostEqual(r["predicted"], pred, delta=0.00002)
            self.assertAlmostEqual(r["error_pct"], 100 * (pred / published[name] - 1), delta=0.01)
        self.assertAlmostEqual(ant["loo_mape"], 1.36, places=2)
        self.assertAlmostEqual(ant["loo_mape_ols"], 1.37, places=2)
        # Forward-looking K >= 3 lab check (e.g., adding a third published lab scale).
        third = fit_shared_slope_wls({"lab_a": (ox, oy), "lab_b": (ax, ay), "lab_c": (ox, oy * 0.5)})
        self.assertEqual(third["n_scales"], 3)
        self.assertEqual(third["slope_q_df"], 2)
        self.assertIn("lab_c", third["labs"])

    def test_reference_pools_blanks_before_averaging_domains(self):
        docs = [("code", 1, 1), ("code", 0, 3), ("news", 2, 2)]
        self.assertEqual(audit_v2.reference_accuracy(docs, {"code", "news"}), 62.5)

    def test_independent_audit_flags_corrupt_evidence(self):
        real_rows = evidence.rows

        def corrupt(path):
            rows = real_rows(path)
            for r in rows:
                r["n_parsed"] = 10
                if path.stem == "meta__muse-wonder" and r["domain"] == "code":
                    r["ok"] = False
            if path.stem == "openai__gpt-4.1":
                rows.pop()
                rows[0]["preds"] = []
                rows[1].update(r_tok=2, raw_r_tok=28, rd_bytes=850)
                for row in rows[1:30]:
                    row["preds"] = ["word", "<think>"] + ["missing"] * 7 + [""]
                    row["acc_ci"] = 2
            return rows

        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            bank = json.loads(audit_v2.BENCH_PATH.read_text())
            code = next(d for d in bank["docs"] if d["domain"] == "code")
            code["masked_text"] += " " + " ".join(code["answers"])
            cal = json.loads(audit_v2.CAL_PATH.read_text())
            cal["meta"]["stress"]["dual"]["up2_mean"] = 0.5
            altered = root / "cal.json"
            altered.write_text(json.dumps(cal))
            stack.enter_context(patch.object(audit_v2, "CAL_PATH", altered))
            prose = next(d for d in bank["docs"] if d["domain"] == "news")
            prose["masked_text"] = prose["masked_text"].replace("___2___", "")
            prose["answers"][1] = prose["answers"][1].upper()
            path = root / "bank.json"
            path.write_text(json.dumps(bank))
            (root / "anpi_v2").mkdir()
            (root / "anpi_v2/sample.py").write_text("tml-" + "a" * 20)
            stack.enter_context(patch.object(audit_v2, "BENCH_PATH", path))
            stack.enter_context(patch.object(audit_v2, "ROOT", root))
            stack.enter_context(patch.object(evidence, "rows", side_effect=corrupt))
            log = stack.enter_context(redirect_stdout(io.StringIO()))
            with self.assertRaises(SystemExit) as error:
                audit_v2.main()
            self.assertEqual(error.exception.code, 1)
            for finding in (
                "[FAIL] All 500 docs",
                "[FAIL] All 3,000 prose blanks",
                "[FAIL] Scored cloze rows",
                "[FAIL] Independent raw-prediction replay",
                "[FAIL] Trace <->",
                "[FAIL] Zero <think>",
                "reference comparison unavailable",
                "Blank-10 truncation/drop",
                "Models echoing literal",
                "Zero models have >2% partial parses",
                "[FAIL] Zero secrets",
            ):
                self.assertIn(finding, log.getvalue())

    def test_original_script_entry_points(self):
        # Exercise the documented standalone commands. Capture output files so a
        # rendering regression cannot modify the checkout while running the test.
        import runpy
        from tests.test_collectors import sdk
        from anpi_v2 import build_v3_page as v3

        allowed = {
            v3.OUT_V3, v3.OUT_IDX, v3.OUT_JSON,
            analyze_v2.OUT_SUMMARY,
            build_v2_page.OUT_JSON,
            build_v2_page.OUT_HTML,
            writeup_numbers.OUT_PATH,
            build_writeup.OUT_MD,
            build_writeup.OUT_HTML,
        }

        def compare(path, content, **kwargs):
            self.assertIn(path, allowed)
            check_release(path, content.encode("utf-8"), path.read_bytes())
            return len(content)

        with patch.object(Path, "write_text", compare), redirect_stdout(io.StringIO()):
            for script in (
                "analyze_v2",
                "build_v2_page",
                "build_v3_page",
                "writeup_numbers",
                "build_writeup",
                "audit_v2",
            ):
                with (
                    self.subTest(script=script),
                    patch.object(sys, "path", [s for s in sys.path if s != str(ROOT)]),
                ):
                    runpy.run_path(
                        str(ROOT / "anpi_v2" / (script + ".py")), run_name="__main__"
                    )
            for script in ("run_cloze_v2", "run_cloze_v2_special", "__main__"):
                with (
                    self.subTest(script=script),
                    patch.object(
                        sys,
                        "path",
                        [s for s in sys.path if s != str(ROOT) or script == "__main__"],
                    ),
                    patch.object(sys, "argv", [script, "--help"]),
                    self.assertRaises(SystemExit) as exit_code,
                ):
                    runpy.run_path(
                        str(ROOT / "anpi_v2" / (script + ".py")), run_name="__main__"
                    )
                self.assertEqual(exit_code.exception.code, 0)
            with (
                sdk(None, None),
                patch.dict("os.environ", {"TINKER_API_KEY": ""}),
                patch.object(sys, "path", [s for s in sys.path if s != str(ROOT)]),
                self.assertRaisesRegex(RuntimeError, "TINKER_API_KEY"),
            ):
                runpy.run_path(
                    str(ROOT / "anpi_v2/build_cloze_v2.py"), run_name="__main__"
                )


class V3CodeHardIntegrityTests(unittest.TestCase):
    """Hard integrity & sanity checks for ANPI v3 Code-Hard benchmark texts and model responses."""

    def test_v3_benchmark_texts_unique_unleaked_and_well_formed(self):
        import re
        bench_path = ROOT / "runs" / "anpi_code_hard_clean82.json"
        self.assertTrue(bench_path.exists(), "Missing clean82 benchmark file")
        obj = json.loads(bench_path.read_text(encoding="utf-8"))
        docs = obj["docs"]
        self.assertEqual(len(docs), 82)
        dids = [d["doc_id"] for d in docs]
        texts = [d["masked_text"] for d in docs]
        self.assertEqual(len(set(dids)), len(docs), "Duplicate doc_id found in clean82 benchmark!")
        self.assertEqual(len(set(texts)), len(docs), "Duplicate masked_text found in clean82 benchmark!")

        for d in docs:
            mt = d["masked_text"]
            ans = d["answers"]
            self.assertEqual(len(ans), 10, f"{d['doc_id']} does not have 10 answers")
            for i in range(1, 11):
                self.assertEqual(mt.count(f"___{i}___"), 1, f"{d['doc_id']} bad marker count for ___{i}___")
            for i, a in enumerate(ans, 1):
                self.assertTrue(isinstance(a, str) and len(a.strip()) >= 1, f"{d['doc_id']} blank {i} empty")
                # Zero-copy guarantee: answer must not appear as a standalone whole word in masked_text
                pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(a)}(?![A-Za-z0-9_])", re.IGNORECASE)
                self.assertIsNone(pat.search(mt), f"{d['doc_id']} leaks answer {a!r} in masked_text!")

    def test_v3_all_models_exact_doc_parity_and_response_replay(self):
        from anpi_v2 import build_v3_page as v3p
        bench_docs = json.loads((ROOT / "runs" / "anpi_code_hard_clean82.json").read_text(encoding="utf-8"))["docs"]
        by_doc = {d["doc_id"]: d for d in bench_docs}
        clean_dids = set(by_doc)
        cal = json.loads((ROOT / "runs" / "anpi_v3_calibrated.json").read_text(encoding="utf-8"))
        v3_models = {m["name"]: m for m in cal["models"]}
        self.assertEqual(len(v3_models), 110)

        self.assertGreater(
            cal["meta"]["code_shared_fit"].get("sigma_x", 0.0), 0.05,
            "Cross-lab sigma_x_code must be strictly positive (not defaulted to 0)!",
        )

        # Map each calibrated model back to its JSONL trace file
        name_to_file = {}
        for disp, fname in v3p.HARD_FILES:
            name_to_file[disp] = fname
        for v2_nm, h_nm in v3p.ALIAS_TO_HARD.items():
            if h_nm in name_to_file:
                name_to_file[v2_nm] = name_to_file[h_nm]

        topups = set()
        for nm, m in v3_models.items():
            self.assertIn(nm, name_to_file, f"Model {nm} missing trace mapping")
            p = v3p.TRACE_DIR / name_to_file[nm]
            self.assertTrue(p.exists(), f"Missing JSONL trace for {nm}: {p}")
            h_nm = v3p.ALIAS_TO_HARD.get(nm, nm)
            max_r = v3p.MAX_RTOK_BY_MODEL.get(nm, v3p.MAX_RTOK_BY_MODEL.get(h_nm, 0))
            seen = {}
            for ln in p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                r = json.loads(ln)
                if r.get("source") == "openrouter":
                    self.assertTrue(r["ok"])
                    self.assertIn(r["doc_id"], clean_dids)
                    self.assertNotIn(r["doc_id"], seen)
                    for token_field in ("raw_r_tok", "r_tok"):
                        self.assertIs(type(r[token_field]), int)
                        self.assertEqual(r[token_field], 0)
                    self.assertEqual(r["n_parsed"], sum(bool(x) for x in r["preds"]))
                    self.assertGreaterEqual(r["n_parsed"], 8)
                    if m["model_id"] not in v3p.V3_ONLY:
                        topups.add((nm, r["doc_id"]))
                if r.get("ok") and r["doc_id"] in clean_dids:
                    if int(r.get("r_tok", 0) or 0) > max_r:
                        continue
                    seen[r["doc_id"]] = r

            # Strict clean82 doc_id parity (>= 70/82 after strict r_tok <= max_r filtering)
            self.assertTrue(
                set(seen.keys()).issubset(clean_dids),
                f"{nm} contains doc_ids outside clean82!",
            )
            self.assertGreaterEqual(
                len(seen), 70,
                f"{nm} has only {len(seen)}/82 clean 0-CoT docs",
            )
            self.assertEqual(m["n_total"], 582, f"{nm} n_total should be 582")

            self.assertEqual(m["n_hard_ok"], len(seen))
            # Independent replay of every response & sanity checks on predictions
            tot_hits = 0
            echo_word_hits = 0
            for did, r in seen.items():
                preds = r.get("preds")
                self.assertIsInstance(preds, list, f"{nm} {did} missing preds list")
                self.assertEqual(len(preds), 10, f"{nm} {did} preds len != 10")
                self.assertLessEqual(int(r.get("r_tok", 0) or 0), max_r, f"{nm} {did} exceeded max_r={max_r}")
                for pred in preds:
                    self.assertIsInstance(pred, str)
                    self.assertNotIn("<think>", pred.lower(), f"{nm} {did} <think> leak in pred")
                    self.assertNotIn("</think>", pred.lower(), f"{nm} {did} </think> leak in pred")
                    if pred.strip().lower() == "word":
                        echo_word_hits += 1
                replay_hits = sum(
                    p_str.strip().lower() == g_str.strip().lower()
                    for p_str, g_str in zip(preds, by_doc[did]["answers"])
                )
                self.assertEqual(replay_hits, r["n_correct"], f"{nm} {did} n_correct replay mismatch")
                tot_hits += replay_hits

            self.assertLess(echo_word_hits, 50, f"{nm} literal 'word' echo pathology ({echo_word_hits})")
            replay_hard = round(100.0 * tot_hits / (len(seen) * 10.0), 2)
            self.assertAlmostEqual(
                m["code_acc_hard"], replay_hard, delta=0.02,
                msg=f"{nm} code_acc_hard mismatch: json={m['code_acc_hard']} replay={replay_hard}",
            )
            expected_comb = round(((tot_hits / (len(seen) * 10.0)) * 820.0 + (m["code_acc_v2"] / 100.0) * 694.0) / 1514.0 * 100.0, 2)
            self.assertAlmostEqual(
                m["code_acc"], expected_comb, delta=0.03,
                msg=f"{nm} combined code_acc mismatch: json={m['code_acc']} expected={expected_comb}",
            )

        # Independent recomputation of General Dual-T1 from frozen 29 anchors (non-tautological!)
        import numpy as np
        from anpi_v2.calibration import OAI_ASC, score_axes
        v2_models = {m["name"]: m for m in build_v2_page.build_data()["models"]}
        v1_models = {m["name"]: m for m in json.loads(build_v2_page.V1_CAL_PATH.read_text(encoding="utf-8"))["models"]}
        anch29 = sorted(
            set(OAI_ASC)
            | {nm for nm in v2_models if nm in v1_models and v1_models[nm].get("is_anchor") and not v1_models[nm].get("template_bypass")}
            | {nm for nm in v2_models if nm in v1_models and v1_models[nm].get("anpi_exact") and not v1_models[nm].get("template_bypass")}
        )
        self.assertEqual(len(anch29), 29)
        self.assertEqual(cal["meta"]["honest"]["standardization_anchors"], anch29)
        self.assertEqual(cal["meta"]["honest"]["v2_only_anchors"], ["Inkling", "Ripple 65B Base"])
        ax = {}
        for nm in set(anch29) | set(v3_models):
            mr = v3_models.get(nm) or v2_models[nm]
            ax[nm] = score_axes(mr["acc_ci"] / 100.0, mr["v1_auc"], mr["v1_top1"] / 100.0)
        mu_cl, sd_cl = float(np.mean([ax[n][0] for n in anch29])), float(np.std([ax[n][0] for n in anch29], ddof=1))
        mu_t1, sd_t1 = float(np.mean([ax[n][2] for n in anch29])), float(np.std([ax[n][2] for n in anch29], ddof=1))
        for nm, m in v3_models.items():
            expected_xd = 0.5 * ((ax[nm][0] - mu_cl) / sd_cl) + 0.5 * ((ax[nm][2] - mu_t1) / sd_t1)
            self.assertAlmostEqual(m["x_dual"], expected_xd, delta=1e-3, msg=f"{nm} x_dual mismatch")

        # Archive snapshot, not a target completion rate.
        from collections import Counter

        histogram = Counter(m["n_hard_ok"] for m in v3_models.values())
        self.assertEqual(len(topups), 45)
        self.assertEqual(histogram, {82: 108, 81: 1, 79: 1})
        self.assertEqual(cal["meta"]["n_hard_complete"], histogram[82])
        self.assertEqual(cal["meta"]["n_hard_accepted"], 9016)
        self.assertEqual(cal["meta"]["n_complete"], 89)
        self.assertEqual(cal["meta"]["presented_blanks_per_model"], 5820)
        for nm, m in v3_models.items():
            if m["model_id"] in v3p.V3_ONLY:
                self.assertNotIn(nm, v2_models)
                self.assertNotIn(nm, anch29)
                expected = (947, 581, 5504) if nm in {"Claude Opus 5.6", "Claude Sonnet 5.6"} else (954, 582, 5514)
                self.assertEqual((m["n_ranked"], m["n_ok"], m["n_scored_blanks"]), expected, nm)
                continue
            self.assertEqual(m["n_ok"], v2_models[nm]["n_ok"] + m["n_hard_ok"])
            self.assertEqual(m["n_scored_blanks"], v2_models[nm]["n_scored_blanks"] + 10 * m["n_hard_ok"])
