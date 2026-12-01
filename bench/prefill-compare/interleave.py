#!/usr/bin/env python3
"""AB/BA interleaved prefill/decode benchmark driver for yuuka vs strix.

On 128 GiB UMA systems only one 35B engine fits in memory at a time. In
``serve`` mode this driver runs one persistent engine process per round across
all requested (corpus, length) cases, exits it to release UMA memory, and then
runs the other engine, alternating yuuka-first / strix-first (AB/BA) across
rounds. In ``cold`` mode each (round, case, engine) spawns a fresh single-shot
process for cold-vs-serve calibration.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

SUITES: dict[str, list[tuple[str, int]]] = {
    "acceptance": [
        ("fixed", 73),
        ("fixed", 128),
        ("fixed", 512),
        ("fixed", 2048),
        ("fixed", 8192),
        ("diverse", 347),
        ("diverse", 512),
        ("diverse", 1337),
        ("diverse", 8192),
    ],
    "quick": [
        ("fixed", 512),
        ("fixed", 2048),
        ("diverse", 512),
    ],
}


def parse_cases(suite: str, custom: str | None) -> list[tuple[str, int]]:
    if custom:
        out: list[tuple[str, int]] = []
        for item in custom.split(","):
            item = item.strip()
            if not item:
                continue
            corpus, sep, length_s = item.partition(":")
            if not sep or corpus not in ("fixed", "diverse"):
                raise ValueError(f"invalid case {item!r}, expected fixed:<len> or diverse:<len>")
            length = int(length_s)
            if length <= 0:
                raise ValueError(f"case length must be positive: {item!r}")
            out.append((corpus, length))
        if not out:
            raise ValueError("--cases produced an empty list")
        return out
    return list(SUITES[suite])


def round_engine_order(round_idx: int) -> list[str]:
    return ["yuuka", "strix"] if round_idx % 2 == 0 else ["strix", "yuuka"]


def decode_mode(decode: int, greedy: bool, decode_once: bool) -> str:
    if decode <= 0:
        return "none"
    if greedy:
        return "greedy-once" if decode_once else "greedy"
    return "fixed-once" if decode_once else "fixed"


def read_telemetry() -> dict[str, object]:
    info: dict[str, object] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                info["mem_available_kib"] = int(line.split()[1])
                break
    except OSError:
        pass
    for path in sorted(glob.glob("/sys/class/drm/card*/device/pp_dpm_sclk")):
        try:
            for line in Path(path).read_text().splitlines():
                if "*" in line:
                    info["gpu_sclk"] = line.strip()
                    break
            if "gpu_sclk" in info:
                break
        except OSError:
            pass
    for path in sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp1_input")):
        try:
            milli_c = int(Path(path).read_text().strip())
            info["gpu_temp_c"] = round(milli_c / 1000.0, 1)
            break
        except (OSError, ValueError):
            pass
    return info


def build_serve_cmd(
    engine: str,
    args: argparse.Namespace,
    max_prompt: int,
) -> list[str]:
    if engine == "yuuka":
        cmd = [
            args.yuuka_bin,
            "-model", args.model,
            "-serve",
            "-max-prompt", str(max_prompt),
            "-max-decode", str(args.decode),
            "-chunk", str(args.chunk),
            "-kv-type", args.kv_type,
        ]
        cmd.extend(args.yuuka_flag)
        return cmd
    return [
        args.strix_bin,
        "--serve",
        args.model,
        str(max_prompt),
        str(args.chunk),
        str(args.decode),
    ]


def build_cold_cmd(
    engine: str,
    args: argparse.Namespace,
    token_file: str,
    length: int,
    logit_path: str,
) -> list[str]:
    if engine == "yuuka":
        cmd = [
            args.yuuka_bin,
            "-model", args.model,
            "-tokens", token_file,
            "-prompt", str(length),
            "-chunk", str(args.chunk),
            "-warmup", str(args.warmup),
            "-reps", str(args.reps),
            "-kv-type", args.kv_type,
        ]
        if args.decode > 0:
            cmd.extend(["-decode", str(args.decode)])
            if not args.fixed_decode:
                cmd.append("-decode-greedy")
            if args.decode_once:
                cmd.append("-decode-once")
        if logit_path != "-":
            cmd.extend(["-logits", logit_path])
        cmd.extend(args.yuuka_flag)
        return cmd

    cmd = [
        args.strix_bin,
        args.model,
        token_file,
        str(length),
        str(args.chunk),
        str(args.warmup),
        str(args.reps),
        logit_path,
    ]
    if args.decode > 0:
        cmd.append(str(args.decode))
        mode = decode_mode(args.decode, not args.fixed_decode, args.decode_once)
        if mode != "fixed":
            cmd.append(mode)
    return cmd


def run_serve_engine(
    engine: str,
    round_idx: int,
    cases: list[tuple[str, int]],
    token_files: dict[str, str],
    args: argparse.Namespace,
    out_dir: Path,
) -> list[dict[str, object]]:
    max_prompt = max(length for _, length in cases)
    cmd = build_serve_cmd(engine, args, max_prompt)
    stderr_path = out_dir / f"r{round_idx}.{engine}.stderr"
    mode_str = decode_mode(args.decode, not args.fixed_decode, args.decode_once)
    records: list[dict[str, object]] = []
    start_load = time.monotonic()

    with open(stderr_path, "w") as err_file:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_file,
            text=True,
            bufsize=1,
        )
        assert proc.stdin is not None and proc.stdout is not None
        try:
            for corpus, length in cases:
                logit_path = "-"
                if args.save_logits:
                    logit_path = str(out_dir / f"r{round_idx}.{engine}.{corpus}.{length}.logits.bin")
                req_line = (
                    f"{token_files[corpus]} {length} {args.chunk} {args.warmup} "
                    f"{args.reps} {args.decode} {mode_str} {logit_path}\n"
                )
                case_start = time.monotonic()
                proc.stdin.write(req_line)
                proc.stdin.flush()
                resp_line = proc.stdout.readline()
                if not resp_line:
                    raise RuntimeError(f"{engine} exited early on round {round_idx} {corpus}:{length}")
                payload = json.loads(resp_line)
                records.append({
                    "mode": "serve",
                    "round": round_idx,
                    "engine": engine,
                    "corpus": corpus,
                    "length": length,
                    "wall_s": round(time.monotonic() - case_start, 3),
                    "result": payload,
                })
        finally:
            proc.stdin.close()
            proc.stdout.close()
            rc = proc.wait()
            if rc != 0:
                tail = stderr_path.read_text()[-4000:]
                raise RuntimeError(f"{engine} failed (rc={rc}) in round {round_idx}:\n{tail}")

    total_s = round(time.monotonic() - start_load, 3)
    print(f"[round {round_idx}] {engine} serve finished {len(cases)} cases in {total_s}s", flush=True)
    return records


def run_cold_case(
    engine: str,
    round_idx: int,
    corpus: str,
    length: int,
    token_file: str,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict[str, object]:
    logit_path = "-"
    if args.save_logits:
        logit_path = str(out_dir / f"r{round_idx}.{engine}.{corpus}.{length}.logits.bin")
    cmd = build_cold_cmd(engine, args, token_file, length, logit_path)
    stderr_path = out_dir / f"r{round_idx}.{engine}.{corpus}.{length}.stderr"
    start = time.monotonic()
    with open(stderr_path, "w") as err_file:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=err_file, text=True)
    if proc.returncode != 0:
        tail = stderr_path.read_text()[-4000:]
        raise RuntimeError(f"{engine} cold failed (rc={proc.returncode}) on {corpus}:{length}:\n{tail}")
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"{engine} produced empty stdout on {corpus}:{length}")
    payload = json.loads(lines[-1])
    wall_s = round(time.monotonic() - start, 3)
    print(f"[round {round_idx}] {engine} cold {corpus}:{length} in {wall_s}s", flush=True)
    return {
        "mode": "cold",
        "round": round_idx,
        "engine": engine,
        "corpus": corpus,
        "length": length,
        "wall_s": wall_s,
        "result": payload,
    }


def prefix_match_len(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n


def summarize(cases: list[tuple[str, int]], records: list[dict[str, object]]) -> tuple[list[dict[str, object]], str]:
    by_key: dict[tuple[str, int, str], list[dict[str, object]]] = {}
    for rec in records:
        key = (str(rec["corpus"]), int(rec["length"]), str(rec["engine"]))
        by_key.setdefault(key, []).append(rec)

    rows: list[dict[str, object]] = []
    lines = [
        "| Corpus / Length | yuuka tok/s | strix tok/s | Ratio | Greedy match |",
        "|---|---:|---:|---:|---|",
    ]
    for corpus, length in cases:
        y_recs = sorted(by_key.get((corpus, length, "yuuka"), []), key=lambda r: int(r["round"]))
        s_recs = sorted(by_key.get((corpus, length, "strix"), []), key=lambda r: int(r["round"]))
        y_tps = [length / (statistics.median(r["result"]["samples_ns"]) / 1e9) for r in y_recs]
        s_tps = [length / (statistics.median(r["result"]["samples_ns"]) / 1e9) for r in s_recs]
        y_med = statistics.median(y_tps) if y_tps else 0.0
        s_med = statistics.median(s_tps) if s_tps else 0.0
        ratio = (y_med / s_med) if s_med > 0 else 0.0

        matches: list[str] = []
        for yr, sr in zip(y_recs, s_recs):
            y_ids = yr["result"].get("decode_ids") or []
            s_ids = sr["result"].get("decode_ids") or []
            if y_ids and s_ids:
                matches.append(f"{prefix_match_len(y_ids, s_ids)}/{min(len(y_ids), len(s_ids))}")
        match_summary = ",".join(matches) if matches else "-"
        rows.append({
            "corpus": corpus,
            "length": length,
            "yuuka_tok_s": round(y_med, 2),
            "strix_tok_s": round(s_med, 2),
            "ratio": round(ratio, 4),
            "greedy_match": matches,
        })
        lines.append(
            f"| {corpus} {length} | {y_med:.1f} | {s_med:.1f} | {ratio:.3f} | {match_summary} |"
        )
    return rows, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yuuka-bin", required=True, help="path to yuuka-compare binary")
    parser.add_argument("--strix-bin", required=True, help="path to strix-compare binary")
    parser.add_argument("--model", required=True, help="path to GGUF model")
    parser.add_argument("--fixed-tokens", required=True, help="fixed corpus int32 token file")
    parser.add_argument("--diverse-tokens", required=True, help="diverse corpus int32 token file")
    parser.add_argument("--output-dir", required=True, help="directory for logs, jsonl, and summary")
    parser.add_argument("--mode", choices=["serve", "cold"], default="serve",
                        help="persistent serve (10 loads / 5 rounds) or cold single-shot (90 loads / 5 rounds)")
    parser.add_argument("--suite", choices=sorted(SUITES), default="acceptance")
    parser.add_argument("--cases", default=None, help="comma-separated override, e.g. fixed:512,diverse:8192")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--decode", type=int, default=64)
    parser.add_argument("--fixed-decode", action="store_true", help="teacher-forced decode instead of greedy")
    parser.add_argument("--decode-once", dest="decode_once", action="store_true", default=True,
                        help="run continuation decode only on the final timed repetition (default)")
    parser.add_argument("--no-decode-once", dest="decode_once", action="store_false",
                        help="run continuation decode on every repetition")
    parser.add_argument("--kv-type", default="f16", choices=["f32", "f16", "q8_0"])
    parser.add_argument("--save-logits", action="store_true", help="write final logits binary files")
    parser.add_argument("--yuuka-flag", action="append", default=[],
                        help="extra flag forwarded to yuuka-compare (repeatable)")
    args = parser.parse_args(argv)

    if args.rounds <= 0:
        raise SystemExit("--rounds must be positive")
    cases = parse_cases(args.suite, args.cases)
    token_files = {"fixed": args.fixed_tokens, "diverse": args.diverse_tokens}
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_wall = time.monotonic()
    telemetry_start = read_telemetry()
    records: list[dict[str, object]] = []
    jsonl_path = out_dir / "records.jsonl"
    with open(jsonl_path, "w") as jf:
        for r in range(args.rounds):
            order = round_engine_order(r)
            if args.mode == "serve":
                for engine in order:
                    batch = run_serve_engine(engine, r, cases, token_files, args, out_dir)
                    for rec in batch:
                        records.append(rec)
                        jf.write(json.dumps(rec) + "\n")
                    jf.flush()
            else:
                for corpus, length in cases:
                    for engine in order:
                        rec = run_cold_case(engine, r, corpus, length, token_files[corpus], args, out_dir)
                        records.append(rec)
                        jf.write(json.dumps(rec) + "\n")
                        jf.flush()

    total_wall_s = round(time.monotonic() - start_wall, 2)
    telemetry_end = read_telemetry()
    rows, markdown = summarize(cases, records)
    summary_payload = {
        "mode": args.mode,
        "rounds": args.rounds,
        "chunk": args.chunk,
        "warmup": args.warmup,
        "reps": args.reps,
        "decode": args.decode,
        "decode_once": args.decode_once,
        "total_wall_s": total_wall_s,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    (out_dir / "summary.md").write_text(markdown)
    print(f"\nCompleted {args.mode} run in {total_wall_s}s\n")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
