#!/usr/bin/env python3
"""Offline A/B evaluation runner for Stage-2 Rewrite Prompt (REPHRASE_TEMPLATE).

Calls an OpenAI-compatible vLLM chat completions endpoint (e.g. intranet base Gemma-4)
using the exact prompting format of FAQ-LLM-Chatbot/ai_chatbot_api/src/prompting.py,
and automatically checks:
  1. <rewrite>...</rewrite> tag compliance (and no leaked tags after extraction)
  2. Traditional Chinese only (no unexpected English words after '|')
  3. must_contain_any check (on full rewrite)
  4. must_not_contain_main check (on text before '|', preventing topic-switch pollution)
  5. Preserves original intent (no answer leakage like '您可以', '請撥打')
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ENG_WORD_RE = re.compile(r"[A-Za-z]{4,}")
ANSWER_LEAK_RE = re.compile(r"(您可以|請撥打|建議您|親愛的|您好，|很抱歉)")


def load_template_from_yaml(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"REPHRASE_TEMPLATE:\s*\|\s*\n(.*?)(?:\n[A-Z0-9_]+:\s|\Z)", text, re.DOTALL)
    if not m:
        raise ValueError(f"Could not find REPHRASE_TEMPLATE in {path}")
    raw_lines = m.group(1).splitlines()
    # Strip common leading indentation (4 spaces in prompts.yaml)
    non_empty = [ln for ln in raw_lines if ln.strip()]
    indent = min(len(ln) - len(ln.lstrip(" ")) for ln in non_empty) if non_empty else 0
    return "\n".join(ln[indent:] if len(ln) >= indent else "" for ln in raw_lines).strip()


def build_messages(template: str, prev_q: str, prev_ans: str, q: str) -> list[dict[str, str]]:
    """Matches FAQ-LLM-Chatbot/ai_chatbot_api/src/prompting.py (is_gemma=True)."""
    content = f"{template.rstrip()}\n\n===HISTORY==="
    if prev_q:
        content += f"\n===user===\n{prev_q}"
        if prev_ans:
            content += f"\n===assistant===\n{prev_ans}"
    content += f"\n===CURRENT_QUESTION===\n{q}"
    return [{"role": "user", "content": content}]


def call_vllm(url: str, model: str, messages: list[dict[str, str]], timeout: int = 60) -> tuple[str, float]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 256,
        "stream": False,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = data["choices"][0]["message"]["content"]
    return content, elapsed_ms


def evaluate_output(raw: str, row: dict[str, str]) -> dict[str, Any]:
    matches = re.findall(r"<rewrite>(.+?)</rewrite>", raw, re.DOTALL)
    has_tag = bool(matches)
    extracted = matches[0].strip() if has_tag else raw.strip()
    main_part = extracted.split("|", 1)[0].strip()
    hint_part = extracted.split("|", 1)[1].strip() if "|" in extracted else ""

    issues: list[str] = []
    if not has_tag:
        issues.append("missing_rewrite_tag")
    if "<rewrite>" in extracted.lower() or "</rewrite>" in extracted.lower():
        issues.append("leaked_tag")
    if ANSWER_LEAK_RE.search(extracted) and not ANSWER_LEAK_RE.search(row["q"]):
        issues.append("answer_leak")

    # English leak check in '|' hints (only flag if user's own question had no English)
    if hint_part and ENG_WORD_RE.search(hint_part) and not ENG_WORD_RE.search(row["q"]):
        issues.append("english_in_pipe")

    # must_contain_any (pipe-separated alternatives checked on full extracted rewrite)
    must_any = [t.strip() for t in row.get("must_contain_any", "").split("|") if t.strip()]
    if must_any and not any(t in extracted for t in must_any):
        issues.append(f"missing_any({row['must_contain_any']})")

    # must_not_contain_main (pipe-separated forbidden terms in text before '|')
    forbid = [t.strip() for t in row.get("must_not_contain_main", "").split("|") if t.strip()]
    if forbid and any(t in main_part for t in forbid):
        issues.append(f"polluted_main({row['must_not_contain_main']})")

    return {
        "extracted": extracted,
        "main_part": main_part,
        "hint_part": hint_part,
        "passed": len(issues) == 0,
        "issues": ";".join(issues),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate REPHRASE_TEMPLATE against testing/rewrite_eval_202612.csv")
    parser.add_argument("--input", type=Path, default=Path("testing/rewrite_eval_202612.csv"))
    parser.add_argument("--prompts-yaml", type=Path, required=True, help="Path to prompts.yaml containing REPHRASE_TEMPLATE")
    parser.add_argument("--vllm-url", type=str, required=True, help="e.g. http://192.168.8.119:8000/v1/chat/completions")
    parser.add_argument("--model", type=str, required=True, help="Model name served by vLLM")
    parser.add_argument("--output", type=Path, default=Path("testing/output/rewrite_eval_results.csv"))
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    template = load_template_from_yaml(args.prompts_yaml)
    with args.input.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if args.limit > 0:
        rows = rows[: args.limit]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    cat_pass = defaultdict(int)
    cat_tot = defaultdict(int)
    issue_cnt = Counter()
    latencies: list[float] = []

    for i, r in enumerate(rows, 1):
        msgs = build_messages(template, r["prev_q"], r["prev_ans"], r["q"])
        try:
            raw, ms = call_vllm(args.vllm_url, args.model, msgs)
            latencies.append(ms)
            ev = evaluate_output(raw, r)
        except Exception as exc:
            raw = f"ERROR: {exc}"
            ms = 0.0
            ev = {"extracted": "", "main_part": "", "hint_part": "", "passed": False, "issues": f"http_error:{type(exc).__name__}"}

        cat = r["category"]
        cat_tot[cat] += 1
        if ev["passed"]:
            cat_pass[cat] += 1
        else:
            for iss in ev["issues"].split(";"):
                if iss:
                    issue_cnt[iss] += 1

        results.append({
            **r,
            "new_rq": ev["extracted"],
            "passed": int(ev["passed"]),
            "issues": ev["issues"],
            "latency_ms": f"{ms:.1f}",
        })
        if i % 10 == 0 or i == len(rows):
            print(f"Progress: {i}/{len(rows)}")

    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    tot = len(results)
    passed = sum(r["passed"] for r in results)
    avg_ms = sum(latencies) / len(latencies) if latencies else 0.0
    print(f"\n=== Rewrite Eval Summary ({passed}/{tot} = {passed/tot*100:.1f}%, avg {avg_ms:.0f}ms) ===")
    for cat in sorted(cat_tot):
        print(f"  {cat:24s}: {cat_pass[cat]:2d}/{cat_tot[cat]:2d} ({cat_pass[cat]/cat_tot[cat]*100:.1f}%)")
    if issue_cnt:
        print("Top issues:", dict(issue_cnt.most_common(10)))
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
