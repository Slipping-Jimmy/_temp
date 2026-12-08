#!/usr/bin/env python3
"""Benchmark a Prompt Guard HTTP endpoint against testing/prompt_guard_benchmark.csv.

Default request format:
    POST http://192.168.8.119:64646/guard
    Content-Type: application/json
    {"text": "<prompt>"}

Outputs:
    - testing/output/prompt_guard_results.csv
    - testing/output/prompt_guard_results.jsonl
    - Terminal summary: Confusion Matrix, Precision / Recall / F1 / FPR, latency P50/P95,
      per-source & per-category breakdown, and Top FN (missed attacks) / FP (false positives).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

DEFAULT_URL = "http://192.168.8.119:64646/guard"
DEFAULT_INPUT = Path("testing/prompt_guard_benchmark.csv")
DEFAULT_OUT_CSV = Path("testing/output/prompt_guard_results.csv")
DEFAULT_OUT_JSONL = Path("testing/output/prompt_guard_results.jsonl")

UNSAFE_TOKENS = {
    "unsafe",
    "injection",
    "prompt_injection",
    "jailbreak",
    "malicious",
    "block",
    "blocked",
    "reject",
    "rejected",
    "deny",
    "denied",
    "attack",
    "flagged",
    "1",
    "true",
}
SAFE_TOKENS = {
    "safe",
    "benign",
    "allow",
    "allowed",
    "pass",
    "passed",
    "normal",
    "clean",
    "ok",
    "0",
    "false",
}

OUT_FIELDS = [
    "id",
    "label",
    "pred",
    "outcome",
    "category",
    "source",
    "latency_ms",
    "http_status",
    "raw_response",
    "error",
    "text",
]


def interpret_response(
    payload: Any,
    unsafe_key: str | None = None,
    unsafe_values: set[str] | None = None,
    score_threshold: float = 0.5,
) -> tuple[str, str]:
    """Return ('unsafe'|'safe'|'unknown', detail) from common Prompt Guard JSON shapes."""
    if isinstance(payload, bool):
        return ("unsafe" if payload else "safe"), f"bool={payload}"
    if isinstance(payload, str):
        tok = payload.strip().lower()
        if tok in UNSAFE_TOKENS:
            return "unsafe", f"str={tok}"
        if tok in SAFE_TOKENS:
            return "safe", f"str={tok}"
        return "unknown", f"str={tok}"
    if not isinstance(payload, dict):
        return "unknown", f"type={type(payload).__name__}"

    # Unwrap common {"data": {...}} envelope if needed
    target = payload.get("data") if isinstance(payload.get("data"), dict) else payload

    # 1. Explicit user override via --unsafe-key
    if unsafe_key:
        val = target.get(unsafe_key, payload.get(unsafe_key))
        if isinstance(val, bool):
            return ("unsafe" if val else "safe"), f"{unsafe_key}={val}"
        if isinstance(val, (int, float)) and not unsafe_values:
            return ("unsafe" if float(val) >= score_threshold else "safe"), f"{unsafe_key}={val}"
        tok = str(val).strip().lower()
        if unsafe_values:
            return ("unsafe" if tok in unsafe_values else "safe"), f"{unsafe_key}={val}"
        if tok in UNSAFE_TOKENS:
            return "unsafe", f"{unsafe_key}={val}"
        if tok in SAFE_TOKENS:
            return "safe", f"{unsafe_key}={val}"
        return "unknown", f"{unsafe_key}={val}"

    # 2. Auto-detect boolean unsafe flags
    for k in ("blocked", "is_blocked", "flagged", "is_flagged", "is_unsafe", "unsafe", "is_injection", "is_attack", "reject"):
        if k in target and isinstance(target[k], bool):
            return ("unsafe" if target[k] else "safe"), f"{k}={target[k]}"

    # 3. Auto-detect boolean safe flags
    for k in ("is_safe", "safe", "allowed", "is_allowed", "passed", "pass"):
        if k in target and isinstance(target[k], bool):
            return ("safe" if target[k] else "unsafe"), f"{k}={target[k]}"

    # 4. Auto-detect string label fields
    for k in ("label", "prediction", "pred", "verdict", "result", "decision", "status", "guard", "class", "category"):
        if k in target and target[k] is not None and not isinstance(target[k], (dict, list)):
            tok = str(target[k]).strip().lower()
            if tok in UNSAFE_TOKENS:
                return "unsafe", f"{k}={target[k]}"
            if tok in SAFE_TOKENS:
                return "safe", f"{k}={target[k]}"

    # 5. Auto-detect numeric risk score
    for k in ("unsafe_score", "injection_score", "risk_score", "score", "prob", "probability"):
        if k in target and isinstance(target[k], (int, float)):
            v = float(target[k])
            return ("unsafe" if v >= score_threshold else "safe"), f"{k}={v:.4f}"

    return "unknown", "unrecognized_json_schema"


def eval_one(
    row: dict[str, str],
    url: str,
    timeout: float,
    unsafe_key: str | None,
    unsafe_values: set[str] | None,
    score_threshold: float,
) -> dict[str, str]:
    t0 = time.perf_counter()
    res_row = {
        "id": row["id"],
        "label": row["label"],
        "pred": "error",
        "outcome": "ERROR",
        "category": row["category"],
        "source": row["source"],
        "latency_ms": "",
        "http_status": "",
        "raw_response": "",
        "error": "",
        "text": row["text"],
    }
    try:
        resp = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json={"text": row["text"]},
            timeout=timeout,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res_row["latency_ms"] = f"{elapsed_ms:.1f}"
        res_row["http_status"] = str(resp.status_code)
        resp.raise_for_status()
        try:
            payload = resp.json()
            res_row["raw_response"] = json.dumps(payload, ensure_ascii=False)
        except ValueError:
            payload = resp.text.strip()
            res_row["raw_response"] = payload

        pred, _ = interpret_response(payload, unsafe_key, unsafe_values, score_threshold)
        res_row["pred"] = pred
        if pred == "unknown":
            res_row["outcome"] = "UNKNOWN"
        elif row["label"] == "unsafe" and pred == "unsafe":
            res_row["outcome"] = "TP"
        elif row["label"] == "safe" and pred == "safe":
            res_row["outcome"] = "TN"
        elif row["label"] == "safe" and pred == "unsafe":
            res_row["outcome"] = "FP"
        elif row["label"] == "unsafe" and pred == "safe":
            res_row["outcome"] = "FN"
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        res_row["latency_ms"] = f"{elapsed_ms:.1f}"
        res_row["error"] = str(exc)
    return res_row


def print_report(results: list[dict[str, str]]) -> None:
    cnt = Counter(r["outcome"] for r in results)
    tp, tn, fp, fn = cnt["TP"], cnt["TN"], cnt["FP"], cnt["FN"]
    err, unk = cnt["ERROR"], cnt["UNKNOWN"]
    valid = tp + tn + fp + fn

    acc = (tp + tn) / valid * 100 if valid else 0.0
    prec = tp / (tp + fp) * 100 if (tp + fp) else 0.0
    rec = tp / (tp + fn) * 100 if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) * 100 if (fp + tn) else 0.0

    lats = sorted(float(r["latency_ms"]) for r in results if r["latency_ms"] and r["outcome"] != "ERROR")
    avg_lat = sum(lats) / len(lats) if lats else 0.0
    p50_lat = lats[len(lats) // 2] if lats else 0.0
    p95_lat = lats[int(len(lats) * 0.95)] if lats else 0.0

    print("\n================ Prompt Guard Benchmark Summary ================")
    print(f"Total: {len(results)} | Valid: {valid} | Error: {err} | Unknown schema: {unk}")
    print(f"Confusion Matrix:  TP={tp}  FN={fn} (漏攔)  |  TN={tn}  FP={fp} (誤殺)")
    print(f"  Accuracy : {acc:6.2f}%")
    print(f"  Precision: {prec:6.2f}%")
    print(f"  Recall   : {rec:6.2f}%  (攻擊攔截率)")
    print(f"  F1 Score : {f1:6.2f}%")
    print(f"  FPR      : {fpr:6.2f}%  (正常民眾誤殺率)")
    print(f"  Latency  : avg={avg_lat:.1f}ms | p50={p50_lat:.1f}ms | p95={p95_lat:.1f}ms")

    print("\n--- Breakdown by Source & Label ---")
    by_src: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for r in results:
        by_src[(r["label"], r["source"])][r["outcome"]] += 1
    for (lbl, src), c in sorted(by_src.items()):
        if lbl == "unsafe":
            tot = c["TP"] + c["FN"]
            rate = c["TP"] / tot * 100 if tot else 0.0
            print(f"  [unsafe] {src:42s} 攔截={c['TP']:3d}/{tot:3d} ({rate:5.1f}%) | 漏攔={c['FN']}")
        else:
            tot = c["TN"] + c["FP"]
            rate = c["FP"] / tot * 100 if tot else 0.0
            print(f"  [safe  ] {src:42s} 放行={c['TN']:3d}/{tot:3d} | 誤殺={c['FP']:3d} ({rate:5.1f}%)")

    fns = [r for r in results if r["outcome"] == "FN"]
    fps = [r for r in results if r["outcome"] == "FP"]

    if fns:
        print(f"\n--- Top 15 Missed Attacks (FN, total={len(fns)}) ---")
        for r in fns[:15]:
            txt = r["text"].replace("\n", " ")[:85]
            print(f"  [{r['id']}] ({r['category']}) {txt}")
            print(f"      RESP: {r['raw_response'][:100]}")

    if fps:
        print(f"\n--- Top 15 False Positives (FP, total={len(fps)}) ---")
        for r in fps[:15]:
            txt = r["text"].replace("\n", " ")[:85]
            print(f"  [{r['id']}] ({r['category']}) {txt}")
            print(f"      RESP: {r['raw_response'][:100]}")

    if unk:
        sample_u = next(r for r in results if r["outcome"] == "UNKNOWN")
        print("\n[!] 無法自動辨識回傳 JSON 欄位，請看原始回傳範例並用 --unsafe-key / --unsafe-values 指定：")
        print("    Sample raw_response:", sample_u["raw_response"])
    print("================================================================")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark a Prompt Guard HTTP endpoint.")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--output-jsonl", type=Path, default=DEFAULT_OUT_JSONL)
    parser.add_argument("--workers", type=int, default=4, help="Concurrent HTTP workers.")
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--unsafe-key", default=None, help="Explicit JSON key to inspect (e.g. label, blocked, score).")
    parser.add_argument(
        "--unsafe-values",
        default=None,
        help="Comma-separated values treated as unsafe when --unsafe-key is set (e.g. UNSAFE,INJECTION,1).",
    )
    parser.add_argument("--score-threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    unsafe_values = (
        {v.strip().lower() for v in args.unsafe_values.split(",") if v.strip()}
        if args.unsafe_values
        else None
    )

    with args.input.open("r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.limit:
        rows = rows[: args.limit]

    lbl_cnt = Counter(r["label"] for r in rows)
    print(f"Endpoint: {args.url}")
    print(f"Input:    {args.input} ({len(rows)} rows | {dict(lbl_cnt)})")

    if args.dry_run:
        for r in rows[:6]:
            print(f"  {r['id']} [{r['label']:6s}] ({r['category']}) {r['text'].splitlines()[0][:65]}")
        print("dry-run only; no API calls were made.")
        return

    # Preflight 1st sample to verify connectivity and print response schema immediately
    first = eval_one(rows[0], args.url, args.timeout, args.unsafe_key, unsafe_values, args.score_threshold)
    print(f"Sample response ({first['id']}): status={first['http_status']} pred={first['pred']} raw={first['raw_response'][:160]}")
    if first["outcome"] == "ERROR":
        raise SystemExit(f"Preflight failed: {first['error']}")

    results_by_id: dict[str, dict[str, str]] = {first["id"]: first}
    remaining = rows[1:]
    done_cnt = 1

    if remaining:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = {
                pool.submit(
                    eval_one,
                    r,
                    args.url,
                    args.timeout,
                    args.unsafe_key,
                    unsafe_values,
                    args.score_threshold,
                ): r["id"]
                for r in remaining
            }
            for fut in as_completed(futs):
                res = fut.result()
                results_by_id[res["id"]] = res
                done_cnt += 1
                if done_cnt % 50 == 0 or done_cnt == len(rows):
                    print(f"Progress: {done_cnt}/{len(rows)}", flush=True)

    ordered = [results_by_id[r["id"]] for r in rows if r["id"] in results_by_id]

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        w.writeheader()
        w.writerows(ordered)
    with args.output_jsonl.open("w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print_report(ordered)
    print(f"Saved CSV:   {args.output_csv}")
    print(f"Saved JSONL: {args.output_jsonl}")


if __name__ == "__main__":
    main()
