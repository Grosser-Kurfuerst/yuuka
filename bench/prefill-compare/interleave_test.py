"""Unit tests for interleave.py using mock serve and cold engine binaries."""

from __future__ import annotations

import json
import math
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interleave  # noqa: E402


MOCK_ENGINE = """#!/usr/bin/env python3
import hashlib, json, pathlib, sys

def prompt_hash(path, prompt):
    data = pathlib.Path(path).read_bytes()
    assert len(data) >= 4 * prompt
    return hashlib.sha256(data[:4 * prompt]).hexdigest()

argv = sys.argv[1:]
is_serve = "-serve" in argv or "--serve" in argv
if is_serve:
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok, prompt, chunk, warmup, reps, decode, mode, logits = line.split()
        p = int(prompt)
        max_prompt = int(argv[argv.index("-max-prompt") + 1]) if "-serve" in argv else int(argv[2])
        assert p <= max_prompt
        d = int(decode)
        r = int(reps)
        base_ns = p * 1000000
        res = {
            "prompt": p,
            "chunk": int(chunk),
            "warmup": int(warmup),
            "top1": 42,
            "samples_ns": [base_ns] * r,
            "prompt_hash": prompt_hash(tok, p),
            "max_prompt_arg": max_prompt,
        }
        if d > 0:
            n_dec = 1 if mode.endswith("-once") else r
            res["decode"] = d
            res["decode_samples_ns"] = [d * 500000] * n_dec
        if mode.startswith("greedy"):
            res["ttft_samples_ns"] = [base_ns] * (1 if mode.endswith("-once") else r)
            res["decode_ids"] = list(range(d))
        print(json.dumps(res), flush=True)
else:
    if "-prompt" in argv:
        p = int(argv[argv.index("-prompt") + 1])
        c = int(argv[argv.index("-chunk") + 1])
        w = int(argv[argv.index("-warmup") + 1])
        r = int(argv[argv.index("-reps") + 1])
        d = int(argv[argv.index("-decode") + 1]) if "-decode" in argv else 0
        greedy = "-decode-greedy" in argv
        once = "-decode-once" in argv
        tok = argv[argv.index("-tokens") + 1]
    else:
        p, c, w, r = int(argv[2]), int(argv[3]), int(argv[4]), int(argv[5])
        d = int(argv[7]) if len(argv) >= 8 else 0
        mode = argv[8] if len(argv) >= 9 else "fixed"
        greedy = mode.startswith("greedy")
        once = mode.endswith("-once")
        tok = argv[1]
    base_ns = p * 1000000
    res = {"prompt": p, "chunk": c, "warmup": w, "top1": 42, "samples_ns": [base_ns] * r}
    res["prompt_hash"] = prompt_hash(tok, p)
    if d > 0:
        n_dec = 1 if once else r
        res["decode"] = d
        res["decode_samples_ns"] = [d * 500000] * n_dec
    if greedy:
        res["ttft_samples_ns"] = [base_ns] * (1 if once else r)
        res["decode_ids"] = list(range(d))
    print(json.dumps(res), flush=True)
"""


class InterleaveTest(unittest.TestCase):
    def _make_mock(self, root: Path, name: str) -> str:
        path = root / name
        path.write_text(MOCK_ENGINE)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return str(path)

    def test_serve_and_cold_ab_ba(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yuuka = self._make_mock(root, "mock-yuuka")
            strix = self._make_mock(root, "mock-strix")
            tok = root / "tok.bin"
            tok.write_bytes(b"\x00" * (4 * 256))

            for mode in ("serve", "cold"):
                out_dir = root / f"out-{mode}"
                rc = interleave.main([
                    "--yuuka-bin", yuuka,
                    "--strix-bin", strix,
                    "--model", str(root / "fake.gguf"),
                    "--fixed-tokens", str(tok),
                    "--diverse-tokens", str(tok),
                    "--output-dir", str(out_dir),
                    "--mode", mode,
                    "--cases", "fixed:128,diverse:256",
                    "--rounds", "2",
                    "--warmup", "1",
                    "--reps", "3",
                    "--decode", "4",
                ])
                self.assertEqual(rc, 0)
                records = [json.loads(line) for line in (out_dir / "records.jsonl").read_text().splitlines()]
                self.assertEqual(len(records), 8)
                # Round 0 starts with yuuka, round 1 starts with strix (AB/BA).
                r0_engines = [r["engine"] for r in records if r["round"] == 0]
                r1_engines = [r["engine"] for r in records if r["round"] == 1]
                self.assertEqual(r0_engines[0], "yuuka")
                self.assertEqual(r1_engines[0], "strix")
                # decode_once default yields 1 decode sample and 3 prefill samples.
                for r in records:
                    self.assertEqual(len(r["result"]["samples_ns"]), 3)
                    self.assertEqual(len(r["result"]["decode_samples_ns"]), 1)
                summary = json.loads((out_dir / "summary.json").read_text())
                self.assertEqual(len(summary["rows"]), 2)
                self.assertEqual(summary["rows"][0]["greedy_match"], ["4/4", "4/4"])

    def test_long_acceptance_serve_and_cold(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yuuka = self._make_mock(root, "mock-yuuka")
            strix = self._make_mock(root, "mock-strix")
            fixed = root / "prompt.i32"
            diverse = root / "diverse-long.i32"
            fixed.write_bytes(b"\x00" * (4 * 8192))
            diverse_data = bytes(range(4)) * 8192 + bytes(range(4, 8)) * (16879 - 8192)
            diverse.write_bytes(diverse_data)

            legacy_cases = interleave.parse_cases("acceptance", None)
            new_cases = interleave.parse_cases("long-acceptance", None)
            self.assertEqual(len(legacy_cases), 9)
            self.assertEqual(set(new_cases) - set(legacy_cases),
                             {("diverse", length) for length in (4127, 8223, 12497, 16879)})
            for mode in ("serve", "cold"):
                out_dir = root / f"long-{mode}"
                rounds = 5 if mode == "serve" else 1
                with patch.dict(interleave.LONG_ACCEPTANCE_TOKEN_SHA256, {
                    "fixed": sha256(fixed.read_bytes()).hexdigest(),
                    "diverse": sha256(diverse_data).hexdigest(),
                }):
                    self.assertEqual(interleave.main([
                        "--yuuka-bin", yuuka, "--strix-bin", strix, "--model", "unused.gguf",
                        "--fixed-tokens", str(fixed), "--diverse-tokens", str(diverse),
                        "--output-dir", str(out_dir), "--suite", "long-acceptance",
                        "--mode", mode, "--rounds", str(rounds), "--no-decode-once",
                    ]), 0)
                records = [json.loads(line) for line in (out_dir / "records.jsonl").read_text().splitlines()]
                self.assertEqual(len(records), 26 * rounds)
                for record in records:
                    result = record["result"]
                    if mode == "serve":
                        self.assertEqual(result["max_prompt_arg"], 16879)
                    if record["corpus"] == "diverse":
                        self.assertEqual(result["prompt_hash"], sha256(diverse_data[:4 * record["length"]]).hexdigest())
                summary = json.loads((out_dir / "summary.json").read_text())
                self.assertEqual(summary["rows"][-1]["length"], 16879)
                if rounds == 5:
                    self.assertEqual(summary["throughput_gate"]["paired_ratio_min_by_corpus"],
                                     {"fixed": 1.15, "diverse": 1.20})
                    self.assertFalse(summary["throughput_gate"]["passed"])
                    self.assertEqual(len(summary["throughput_gate"]["missed_cases"]), 13)
                    markdown = (out_dir / "summary.md").read_text()
                    self.assertIn("Fixed paired ratio ≥ 1.15 in 0/5 cases.", markdown)
                    self.assertIn("Diverse paired ratio ≥ 1.20 in 0/8 cases.", markdown)
                else:
                    self.assertNotIn("throughput_gate", summary)

    def test_long_context_preserves_cases_and_runs_tail_lengths(self) -> None:
        previous = interleave.parse_cases("long-acceptance", None)
        current = interleave.parse_cases("long-context", None)
        existing = previous[:-1] + [("diverse", 16384), previous[-1], ("diverse", 32768), ("diverse", 65536)]
        self.assertEqual(current, existing + [("diverse", 32901), ("diverse", 65473)])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            yuuka = self._make_mock(root, "mock-yuuka")
            strix = self._make_mock(root, "mock-strix")
            fixed = root / "prompt.i32"
            diverse = root / "diverse-64k.i32"
            fixed.write_bytes(bytes(range(4)) * 8192)
            diverse_data = bytes(range(4, 8)) * 16879 + bytes(range(8, 12)) * (65536 - 16879)
            diverse.write_bytes(diverse_data)
            out = root / "context"
            inputs = {"fixed": sha256(fixed.read_bytes()).hexdigest(),
                      "diverse": sha256(diverse_data).hexdigest()}
            with patch.dict(interleave.LONG_CONTEXT_TOKEN_SHA256, inputs):
                self.assertEqual(interleave.main([
                    "--yuuka-bin", yuuka, "--strix-bin", strix, "--model", "unused.gguf",
                    "--fixed-tokens", str(fixed), "--diverse-tokens", str(diverse),
                    "--output-dir", str(out), "--suite", "long-context", "--rounds", "1",
                    "--warmup", "0", "--reps", "1", "--decode", "0",
                ]), 0)
                diverse.write_bytes(diverse_data[:-4] + bytes(4))
                with self.assertRaisesRegex(ValueError, "frozen long-context input"):
                    interleave.inspect_tokens(current, {"fixed": str(fixed), "diverse": str(diverse)},
                                              Namespace(mode="serve", suite="long-context", fixed_decode=False))
            records = [json.loads(line) for line in (out / "records.jsonl").read_text().splitlines()]
            self.assertEqual(
                [(record["engine"], record["corpus"], record["length"]) for record in records],
                [(engine, corpus, length) for engine in ("yuuka", "strix") for corpus, length in current],
            )
            for record in records:
                self.assertEqual(record["result"]["max_prompt_arg"], 65536)
                if record["corpus"] == "diverse":
                    self.assertEqual(record["result"]["prompt_hash"],
                                     sha256(diverse_data[:4 * record["length"]]).hexdigest())
            summary = json.loads((out / "summary.json").read_text())
            self.assertNotIn("throughput_gate", summary)
            self.assertEqual(summary["throughput_targets"]["short_threshold"]["cases"], 4)
            self.assertEqual(summary["throughput_targets"]["long_target"]["cases"], 9)
            self.assertIn("### Fixed reference", (out / "summary.md").read_text())

    def test_complete_chats_share_capacity_and_alternate_engine_order(self) -> None:
        cases = [("chat-serving", 39150), ("chat-handoff", 85281)]
        self.assertEqual(interleave.parse_cases("long-chats", None), cases)
        with self.assertRaisesRegex(ValueError, "complete rendered chat length"):
            interleave.parse_cases("long-chats", "chat-handoff:8192")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = {}
            for i, (name, length) in enumerate(cases):
                data = bytes([i + 1]) * (4 * length)
                (root / f"{name}.i32").write_bytes(data)
                inputs[name] = sha256(data).hexdigest()
            run = ["--yuuka-bin", self._make_mock(root, "yuuka"), "--strix-bin", self._make_mock(root, "strix"),
                   "--model", "mock.gguf", "--output-dir", str(root / "out"), "--suite", "long-chats",
                   "--chat-dir", str(root), "--rounds", "2", "--reps", "1"]
            with patch.dict(interleave.CHAT_TOKEN_SHA256, inputs):
                self.assertEqual(interleave.main(run), 0)
                records = [json.loads(line) for line in (root / "out/records.jsonl").read_text().splitlines()]
                self.assertEqual([(r["engine"], r["corpus"], r["length"]) for r in records],
                                 [(engine, name, n) for engine in ("yuuka", "strix", "strix", "yuuka")
                                  for name, n in cases])
                for r in records:
                    self.assertEqual(r["result"]["max_prompt_arg"], 85281)
                    self.assertEqual(r["result"]["prompt_hash"], inputs[r["corpus"]])
            with self.assertRaisesRegex(ValueError, "frozen long-chats input"):
                interleave.inspect_tokens(cases, {name: str(root / f"{name}.i32") for name, _ in cases},
                                          Namespace(mode="serve", suite="long-chats", fixed_decode=False))

    def test_long_context_split_and_full_precision(self) -> None:
        rows = [
            {"corpus": corpus, "length": length, "paired_ratio": ratio, "yuuka_tok_s": 1.0,
             "strix_tok_s": 1.0, "greedy_match": []}
            for corpus, length, ratio in [
                ("fixed", 512, 0.5), ("diverse", 4127, 1.10),
                ("diverse", 8192, math.nextafter(1.15, 0.0)), ("diverse", 65536, 1.15),
            ]
        ]
        outcomes, _ = interleave.summarize_long_context(rows)
        self.assertEqual(outcomes["short_threshold"], {"ratio": 1.10, "cases": 1, "below_lengths": []})
        self.assertEqual(outcomes["long_target"], {"ratio": 1.15, "cases": 2, "below_lengths": [8192]})

    def test_long_gate_requires_frozen_inputs_and_full_protocol(self) -> None:
        args = Namespace(suite="long-acceptance", cases=None, rounds=5, chunk=512,
                         warmup=1, reps=3, decode=64, fixed_decode=False,
                         decode_once=False, yuuka_flag=[])
        inputs = {name: {"sha256": digest}
                  for name, digest in interleave.LONG_ACCEPTANCE_TOKEN_SHA256.items()}
        self.assertTrue(interleave.is_long_acceptance_run(args, inputs))
        self.assertTrue(interleave.is_long_acceptance_run(Namespace(**(vars(args) | {"rounds": 7})), inputs))
        for override in ({"rounds": 1}, {"rounds": 3}, {"cases": "diverse:16879"}, {"decode_once": True},
                         {"yuuka_flag": ["-kv-type=q8_0"]}):
            self.assertFalse(interleave.is_long_acceptance_run(Namespace(**(vars(args) | override)), inputs))
        inputs["diverse"]["sha256"] = "wrong"
        self.assertFalse(interleave.is_long_acceptance_run(args, inputs))

    def test_long_gate_enforces_each_corpus_boundary(self) -> None:
        rows = [
            {"corpus": corpus, "length": length, "paired_ratio": 1.15 if corpus == "fixed" else 1.20}
            for corpus, length in interleave.parse_cases("long-acceptance", None)
        ]
        self.assertTrue(interleave.long_acceptance_gate(rows)["passed"])
        for corpus, length, minimum in (("fixed", 73, 1.15), ("diverse", 16879, 1.20)):
            with self.subTest(corpus=corpus, length=length):
                below = [row | {"paired_ratio": math.nextafter(minimum, 0.0)}
                         if (row["corpus"], row["length"]) == (corpus, length) else row
                         for row in rows]
                gate = interleave.long_acceptance_gate(below)
                self.assertFalse(gate["passed"])
                self.assertEqual(gate["missed_cases"], [{"corpus": corpus, "length": length}])

    def test_pairing_matches_round_ids_and_rejects_invalid_records(self) -> None:
        args = Namespace(rounds=3, reps=3, decode=0, fixed_decode=False)
        cases = [("fixed", 512)]
        records = [
            {"corpus": "fixed", "length": 512, "round": round_idx,
             "engine": engine, "result": {"prompt": 512, "samples_ns": [ns - 1, ns, ns + 19]}}
            for engine, times in [("yuuka", [100, 200, 400]), ("strix", [100, 400, 300])]
            for round_idx, ns in enumerate(times)
        ]
        rows, _ = interleave.summarize(cases, records[::-1], args)
        self.assertEqual(rows[0]["ratio"], 1.5)
        self.assertEqual(rows[0]["paired_ratio"], 1.0)
        with self.assertRaisesRegex(ValueError, "missing benchmark record"):
            interleave.summarize(cases, records[:-1], args)
        with self.assertRaisesRegex(ValueError, "duplicate benchmark record"):
            interleave.summarize(cases, records + records[:1], args)
        records[-1]["result"]["samples_ns"][0] = 0
        with self.assertRaisesRegex(ValueError, "positive timings"):
            interleave.summarize(cases, records, args)


if __name__ == "__main__":
    unittest.main()
