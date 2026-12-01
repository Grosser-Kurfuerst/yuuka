"""Unit tests for interleave.py using mock serve and cold engine binaries."""

from __future__ import annotations

import json
from pathlib import Path
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import interleave  # noqa: E402


MOCK_ENGINE = """#!/usr/bin/env python3
import json, sys

argv = sys.argv[1:]
is_serve = "-serve" in argv or "--serve" in argv
if is_serve:
    for line in sys.stdin:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        tok, prompt, chunk, warmup, reps, decode, mode, logits = line.split()
        p = int(prompt)
        d = int(decode)
        r = int(reps)
        base_ns = p * 1000000
        res = {
            "prompt": p,
            "chunk": int(chunk),
            "warmup": int(warmup),
            "top1": 42,
            "samples_ns": [base_ns] * r,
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
    else:
        p, c, w, r = int(argv[2]), int(argv[3]), int(argv[4]), int(argv[5])
        d = int(argv[7]) if len(argv) >= 8 else 0
        mode = argv[8] if len(argv) >= 9 else "fixed"
        greedy = mode.startswith("greedy")
        once = mode.endswith("-once")
    base_ns = p * 1000000
    res = {"prompt": p, "chunk": c, "warmup": w, "top1": 42, "samples_ns": [base_ns] * r}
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
            tok.write_bytes(b"\x00" * 16)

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


if __name__ == "__main__":
    unittest.main()
