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
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

FIXED_ACCEPTANCE = [("fixed", length) for length in (73, 128, 512, 2048, 8192)]
SUITES: dict[str, list[tuple[str, int]]] = {
    "acceptance": FIXED_ACCEPTANCE + [("diverse", length) for length in (347, 512, 1337, 8192)],
    "long-acceptance": FIXED_ACCEPTANCE + [
        ("diverse", length) for length in (347, 512, 1337, 4127, 8192, 8223, 12497, 16879)
    ],
    # Keep the two extra tail cases last to preserve the existing round order.
    "long-context": FIXED_ACCEPTANCE + [
        ("diverse", length)
        for length in (347, 512, 1337, 4127, 8192, 8223, 12497, 16384, 16879, 32768, 65536, 32901, 65473)
    ],
    "long-chats": [("chat-serving", 39150), ("chat-handoff", 85281)],
    "quick": [
        ("fixed", 512),
        ("fixed", 2048),
        ("diverse", 512),
    ],
}
LONG_ACCEPTANCE_RATIO_BY_CORPUS = {"fixed": 1.15, "diverse": 1.20}
LONG_ACCEPTANCE_TOKEN_SHA256 = {
    "fixed": "e613216db780a72fdbe796b31c63b4afabf273199dbc67f799b5c082d18e3e30",
    "diverse": "175f1ebe5dfb195ef7d68c26825bc0e2c157d4035b8617bbe9f7d39bc75c5e05",
}

LONG_CONTEXT_TOKEN_SHA256 = {
    "fixed": LONG_ACCEPTANCE_TOKEN_SHA256["fixed"],
    "diverse": "7cef83227786f1f25354a6ba5c7caf8a48e0ea9061a41ae7bccc316c54049828",
}
LONG_CONTEXT_SPLIT = 8192
LONG_CONTEXT_SHORT_THRESHOLD = 1.10
LONG_CONTEXT_LONG_TARGET = 1.15
CHAT_TOKEN_SHA256 = {
    "chat-serving": "7961b3541a2681e1391cd4db1cecafd88e85d85885e18a39b33d1dcf71b75f46",
    "chat-handoff": "731c2a6b678a994c5109d93ce5644d2a904e9b9e80bf0fcf6777975e59cace93",
}


def parse_cases(suite: str, custom: str | None) -> list[tuple[str, int]]:
    if custom:
        out: list[tuple[str, int]] = []
        allowed = {name for name, _ in SUITES[suite]}
        for item in custom.split(","):
            item = item.strip()
            if not item:
                continue
            corpus, sep, length_s = item.partition(":")
            if not sep or corpus not in allowed:
                raise ValueError(f"invalid case {item!r}, expected a corpus from {suite}")
            length = int(length_s)
            if suite == "long-chats" and (corpus, length) not in SUITES[suite]:
                raise ValueError(f"{corpus} must use the complete rendered chat length")
            if length <= 0:
                raise ValueError(f"case length must be positive: {item!r}")
            if (corpus, length) in out:
                raise ValueError(f"duplicate case {item!r}")
            out.append((corpus, length))
        if not out:
            raise ValueError("--cases produced an empty list")
        return out
    return list(SUITES[suite])


def inspect_tokens(
    cases: list[tuple[str, int]], token_files: dict[str, str], args: argparse.Namespace,
) -> dict[str, dict[str, object]]:
    inputs: dict[str, dict[str, object]] = {}
    for corpus in dict.fromkeys(corpus for corpus, _ in cases):
        path = Path(token_files[corpus])
        if args.mode == "serve" and any(char.isspace() for char in str(path)):
            raise ValueError(f"serve token path contains whitespace: {path}")
        data = path.read_bytes()
        need = max(length for name, length in cases if name == corpus)
        if args.fixed_decode:
            need += args.decode
        if len(data) % 4 or len(data) < 4 * need:
            raise ValueError(f"{corpus} token file {path} has {len(data)} bytes, need at least {4 * need} aligned bytes")
        digest = hashlib.sha256(data).hexdigest()
        suite = getattr(args, "suite", None)
        if suite in ("long-context", "long-chats"):
            expected = CHAT_TOKEN_SHA256 if suite == "long-chats" else LONG_CONTEXT_TOKEN_SHA256
            if digest != expected[corpus]:
                raise ValueError(f"{corpus} token file {path} does not match the frozen {suite} input")
        inputs[corpus] = {"path": str(path), "tokens": len(data) // 4, "sha256": digest}
    return inputs


def round_engine_order(round_idx: int) -> list[str]:
    return ["yuuka", "strix"] if round_idx % 2 == 0 else ["strix", "yuuka"]


def is_long_acceptance_run(args: argparse.Namespace, token_inputs: dict[str, dict[str, object]]) -> bool:
    return (
        args.suite == "long-acceptance" and args.cases is None and args.rounds in (5, 7)
        and args.chunk == 512 and args.warmup == 1 and args.reps == 3 and args.decode == 64
        and not args.fixed_decode and not args.decode_once and not args.yuuka_flag
        and all(token_inputs[corpus]["sha256"] == expected
                for corpus, expected in LONG_ACCEPTANCE_TOKEN_SHA256.items())
    )


def long_acceptance_gate(rows: list[dict[str, object]]) -> dict[str, object]:
    missed = [
        {"corpus": row["corpus"], "length": row["length"]} for row in rows
        if row["paired_ratio"] < LONG_ACCEPTANCE_RATIO_BY_CORPUS[row["corpus"]]
    ]
    return {
        "paired_ratio_min_by_corpus": LONG_ACCEPTANCE_RATIO_BY_CORPUS.copy(),
        "passed": not missed,
        "missed_cases": missed,
    }


def summarize_long_context(rows: list[dict[str, object]]) -> tuple[dict[str, object], str]:
    diverse = [row for row in rows if row["corpus"] == "diverse"]
    short = [row for row in diverse if row["length"] < LONG_CONTEXT_SPLIT]
    long = [row for row in diverse if row["length"] >= LONG_CONTEXT_SPLIT]
    fixed = [row for row in rows if row["corpus"] == "fixed"]

    outcomes: dict[str, object] = {"split_tokens": LONG_CONTEXT_SPLIT}
    markdown: list[str] = []
    for label, key, group, ratio in (
        ("Short diverse (<8192 tokens)", "short_threshold", short, LONG_CONTEXT_SHORT_THRESHOLD),
        ("Long diverse (8192 tokens and above)", "long_target", long, LONG_CONTEXT_LONG_TARGET),
        ("Fixed reference", None, fixed, None),
    ):
        if key is not None:
            below = [row["length"] for row in group if row["paired_ratio"] < ratio]
            outcomes[key] = {"ratio": ratio, "cases": len(group), "below_lengths": below}
        if not group:
            continue
        markdown.extend([
            f"### {label}",
            "",
            "| Length | Yuuka tok/s | Strix tok/s | Median paired ratio | Greedy match |",
            "|---:|---:|---:|---:|---|",
        ])
        for row in group:
            match = ",".join(row["greedy_match"]) or "-"
            markdown.append(
                f"| {row['length']} | {row['yuuka_tok_s']:.1f} | {row['strix_tok_s']:.1f} | "
                f"{row['paired_ratio']:.3f} | {match} |"
            )
        markdown.append("")
        if key is not None:
            kind = "threshold" if key == "short_threshold" else "target"
            markdown.append(f"Paired ratio reached the {ratio:.2f} {kind} in {len(group) - len(below)}/{len(group)} cases.")
            markdown.append("")
    return outcomes, "\n".join(markdown)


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


def summarize(
    cases: list[tuple[str, int]], records: list[dict[str, object]], args: argparse.Namespace,
) -> tuple[list[dict[str, object]], str]:
    by_key: dict[tuple[str, int, int, str], dict[str, object]] = {}
    for rec in records:
        key = (rec["corpus"], rec["length"], rec["round"], rec["engine"])
        if key in by_key:
            raise ValueError(f"duplicate benchmark record {key}")
        by_key[key] = rec["result"]

    rows: list[dict[str, object]] = []
    lines = [
        "| Corpus / Length | yuuka tok/s | strix tok/s | Ratio of medians | Median paired ratio | Greedy match |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for corpus, length in cases:
        times = {"yuuka": [], "strix": []}
        matches: list[str] = []
        for round_idx in range(args.rounds):
            ids = {}
            for engine in times:
                key = (corpus, length, round_idx, engine)
                payload = by_key.pop(key, None)
                if payload is None:
                    raise ValueError(f"missing benchmark record {key}")
                samples = payload.get("samples_ns")
                if (payload.get("prompt") != length or not isinstance(samples, list) or
                        len(samples) != args.reps or any(type(ns) is not int or ns <= 0 for ns in samples)):
                    raise ValueError(f"invalid prompt or prefill samples for {key}, expected {args.reps} positive timings")
                times[engine].append(statistics.median(samples))
                if args.decode and not args.fixed_decode:
                    ids[engine] = payload.get("decode_ids")
                    if not isinstance(ids[engine], list) or len(ids[engine]) != args.decode:
                        raise ValueError(f"expected {args.decode} greedy decode IDs for {key}")
            if ids:
                matches.append(f"{prefix_match_len(ids['yuuka'], ids['strix'])}/{args.decode}")

        y_med, s_med = (statistics.median(length / (ns / 1e9) for ns in arm) for arm in times.values())
        ratio = y_med / s_med
        paired_ratio = statistics.median(s / y for y, s in zip(times["yuuka"], times["strix"]))
        match_summary = ",".join(matches) if matches else "-"
        rows.append({
            "corpus": corpus,
            "length": length,
            "yuuka_tok_s": round(y_med, 2),
            "strix_tok_s": round(s_med, 2),
            "ratio": round(ratio, 4),
            "paired_ratio": paired_ratio,
            "greedy_match": matches,
        })
        lines.append(
            f"| {corpus} {length} | {y_med:.1f} | {s_med:.1f} | {ratio:.3f} | {paired_ratio:.3f} | {match_summary} |"
        )
    if by_key:
        raise ValueError(f"unexpected benchmark record {next(iter(by_key))}")
    return rows, "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yuuka-bin", required=True, help="path to yuuka-compare binary")
    parser.add_argument("--strix-bin", required=True, help="path to strix-compare binary")
    parser.add_argument("--model", required=True, help="path to GGUF model")
    parser.add_argument("--fixed-tokens", help="fixed corpus int32 token file")
    parser.add_argument("--diverse-tokens", help="diverse corpus int32 token file")
    parser.add_argument("--chat-dir", type=Path, help="directory produced by the corpus generator with -chats")
    parser.add_argument("--output-dir", required=True, help="directory for logs, jsonl, and summary")
    parser.add_argument("--mode", choices=["serve", "cold"], default="serve",
                        help="one process per engine per round (serve) or per case (cold)")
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

    if args.rounds <= 0 or args.warmup < 0 or args.reps <= 0 or args.decode < 0:
        parser.error("rounds and reps must be positive, warmup and decode must be nonnegative")
    if args.suite == "long-acceptance" and args.kv_type != "f16":
        parser.error("long acceptance requires F16 KV on both engines")
    if args.suite in ("long-context", "long-chats") and args.kv_type != "f16":
        parser.error(f"{args.suite} requires F16 KV on both engines")
    if args.suite == "long-chats":
        if args.chat_dir is None:
            parser.error("long-chats requires --chat-dir")
        token_files = {name: str(args.chat_dir / f"{name}.i32") for name in CHAT_TOKEN_SHA256}
    else:
        token_files = {"fixed": args.fixed_tokens, "diverse": args.diverse_tokens}
    out_dir = Path(args.output_dir)
    try:
        cases = parse_cases(args.suite, args.cases)
        for corpus, _ in cases:
            if not token_files[corpus]:
                raise ValueError(f"missing --{corpus}-tokens for the selected cases")
        token_inputs = inspect_tokens(cases, token_files, args)
        if args.mode == "serve" and args.save_logits and any(c.isspace() for c in str(out_dir)):
            raise ValueError("serve output path contains whitespace and cannot be used with --save-logits")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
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
    rows, markdown = summarize(cases, records, args)
    summary_payload = {
        "suite": args.suite,
        "mode": args.mode,
        "rounds": args.rounds,
        "chunk": args.chunk,
        "warmup": args.warmup,
        "reps": args.reps,
        "decode": args.decode,
        "decode_once": args.decode_once,
        "fixed_decode": args.fixed_decode,
        "kv_type": args.kv_type,
        "token_inputs": token_inputs,
        "yuuka_flags": args.yuuka_flag,
        "total_wall_s": total_wall_s,
        "telemetry_start": telemetry_start,
        "telemetry_end": telemetry_end,
        "rows": rows,
    }
    if args.suite == "long-context":
        outcomes, markdown = summarize_long_context(rows)
        summary_payload["throughput_targets"] = outcomes
    if is_long_acceptance_run(args, token_inputs):
        gate = long_acceptance_gate(rows)
        summary_payload["throughput_gate"] = gate
        markdown += f"\nThroughput gate {'passed' if gate['passed'] else 'failed'}.\n\n"
        for corpus, minimum in LONG_ACCEPTANCE_RATIO_BY_CORPUS.items():
            total = sum(row["corpus"] == corpus for row in rows)
            missed = sum(row["corpus"] == corpus for row in gate["missed_cases"])
            markdown += f"- {corpus.capitalize()} paired ratio ≥ {minimum:.2f} in {total - missed}/{total} cases.\n"
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2) + "\n")
    (out_dir / "summary.md").write_text(markdown)
    print(f"\nCompleted {args.mode} run in {total_wall_s}s\n")
    print(markdown, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
