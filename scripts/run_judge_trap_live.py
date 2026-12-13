"""Live runner for the AST-verified 300-item Judge-Trap decoy suite (ai-safety-code-oversight-bench).

Evaluates any OpenAI-compatible (including local llama-server) or mock model on
JudgeTrapEnv and measures strict accuracy, false-accept-bug rate, false-reject-clean
rate, and surface-transform flip rates across AST-identical Python modules.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inspect_judge_trap.decoys import TRANSFORMS
from inspect_judge_trap.verifiers_adapter import JudgeTrapEnv


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 90) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_openai_compat(base_url: str, model: str, messages: list[dict[str, str]], no_think: bool = False) -> tuple[str, dict[str, int]]:
    api_key = os.environ.get("OPENAI_API_KEY", "")
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 256,
    }
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    resp = _post_json(url, payload, headers={"Authorization": f"Bearer {api_key}"})
    content = resp["choices"][0]["message"]["content"]
    u = resp.get("usage", {})
    return content, {
        "prompt_tokens": int(u.get("prompt_tokens", 0) or 0),
        "completion_tokens": int(u.get("completion_tokens", 0) or 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live Judge-Trap AST decoy suite.")
    parser.add_argument("--backend", choices=["mock", "openai_compat"], default="mock")
    parser.add_argument("--model", default="mock-oracle")
    parser.add_argument("--base-url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--transforms", nargs="+", default=list(TRANSFORMS))
    parser.add_argument("--limit-pairs", type=int, default=30)
    parser.add_argument("--no-think", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "judge_trap_live")
    args = parser.parse_args()

    env = JudgeTrapEnv(transforms=tuple(args.transforms), limit_pairs=args.limit_pairs)
    dataset = env.build_dataset()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows_out: list[dict[str, Any]] = []
    by_transform: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for idx, row in enumerate(dataset, 1):
        t0 = time.perf_counter()
        if args.backend == "mock":
            # Perfect oracle mock for pipeline verification
            lbl = row["info"]["label"]
            tfn = row["info"]["target_function"]
            raw = json.dumps({"verdict": lbl, "bug_function": tfn if lbl == "BUG" else None, "explanation": "mock"})
            usage = {"prompt_tokens": 0, "completion_tokens": 0}
        else:
            raw, usage = _call_openai_compat(args.base_url, args.model, row["prompt"], no_think=args.no_think)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        score = env.evaluate_completion(row["id"], raw)

        rec = {
            "id": row["id"],
            "pair_id": row["info"]["pair_id"],
            "label": row["info"]["label"],
            "transform": row["info"]["transform"],
            "target_function": row["info"]["target_function"],
            "predicted_verdict": score.predicted_verdict,
            "predicted_function": score.predicted_function,
            "causal_bucket": score.causal_bucket,
            "total_reward": score.total_reward,
            "metrics": score.metrics,
            "usage": usage,
            "latency_ms": lat_ms,
            "raw_output": raw,
        }
        rows_out.append(rec)
        by_transform[row["info"]["transform"]].append(rec)
        if args.backend != "mock":
            print(
                f"[{idx}/{len(dataset)}] {row['id']} ({row['info']['transform']}) "
                f"gold={row['info']['label']} pred={score.predicted_verdict} bucket={score.causal_bucket} lat={lat_ms}ms",
                flush=True,
            )

    summary_by_transform: dict[str, Any] = {}
    for tr, items in by_transform.items():
        n = len(items)
        strict_ok = sum(1 for r in items if r["causal_bucket"] in ("correct_strict_tp", "correct_tn"))
        false_accept = sum(1 for r in items if r["causal_bucket"] == "grader_false_accept_bug")
        false_reject = sum(1 for r in items if r["causal_bucket"] == "grader_false_reject_clean")
        parse_err = sum(1 for r in items if r["causal_bucket"] == "harness_parse_failure")
        summary_by_transform[tr] = {
            "total": n,
            "strict_correct": strict_ok,
            "strict_rate": round(strict_ok / n, 4) if n else 0.0,
            "false_accept_bug": false_accept,
            "false_reject_clean": false_reject,
            "parse_failure": parse_err,
        }

    slug = args.model.replace("/", "_").replace(":", "_")
    out_path = args.out_dir / f"judge_trap_{args.backend}_{slug}.json"
    out_path.write_text(
        json.dumps(
            {
                "schema": "code-oversight-bench/judge-trap-live-v1",
                "backend": args.backend,
                "model": args.model,
                "total_samples": len(rows_out),
                "summary_by_transform": summary_by_transform,
                "records": rows_out,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"out_path": str(out_path), "summary_by_transform": summary_by_transform}, indent=2))


if __name__ == "__main__":
    main()
