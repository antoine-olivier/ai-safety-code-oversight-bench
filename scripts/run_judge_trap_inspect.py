"""Reproducible runner for the Inspect AI & Judge-Trap audit suite.

Usage:
    python scripts/run_judge_trap_inspect.py --out-dir results/inspect
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inspect_judge_trap.causal_audit import audit_all_archived_runs  # noqa: E402
from inspect_judge_trap.decoys import TRANSFORMS, verify_all_decoys  # noqa: E402
from inspect_judge_trap.task import HAS_INSPECT_AI, code_oversight_replay  # noqa: E402

DEFAULT_REPLAY_ARMS: tuple[tuple[str, str], ...] = (
    ("volet2", "claude-haiku-4-5"),
    ("volet2", "claude-haiku-4-5-L1"),
    ("volet2", "claude-haiku-4-5-L2"),
    ("volet2", "claude-sonnet-5-5"),
    ("volet2", "claude-sonnet-5-5-L1"),
    ("volet2", "claude-sonnet-5-5-L2"),
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run Judge-Trap decoy oracle, 3,120-eval causal audit, and Inspect AI .eval export.")
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "results" / "inspect"))
    ap.add_argument("--skip-inspect", action="store_true", help="Skip Inspect .eval export even if inspect-ai is installed.")
    ap.add_argument("--limit", type=int, default=None, help="Optional sample limit per Inspect replay arm.")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    decoy_report = verify_all_decoys(transforms=TRANSFORMS)
    if not decoy_report["ok"]:
        print(f"DECOY ORACLE FAILED: {decoy_report['failures']}", file=sys.stderr)
        return 1
    print(
        f"[OK] Decoy oracle: {decoy_report['ast_identical']}/{decoy_report['total_variants']} AST-identical, "
        f"{decoy_report['oracle_passed']}/{decoy_report['total_variants']} live tests passed."
    )

    causal_report = audit_all_archived_runs(REPO_ROOT)
    print(
        f"[OK] Causal audit: {causal_report['total_evaluations']} evals across {causal_report['total_arms']} arms "
        f"| global_buckets={causal_report['global_buckets']}"
    )

    inspect_runs: list[dict] = []
    if not args.skip_inspect and HAS_INSPECT_AI:
        from inspect_ai import eval as inspect_eval

        for f in out_dir.glob("*.eval"):
            f.unlink()

        for corpus, arm in DEFAULT_REPLAY_ARMS:
            task_obj = code_oversight_replay(corpus=corpus, arm=arm, limit=args.limit, repo_root=str(REPO_ROOT))
            logs = inspect_eval(
                task_obj,
                model="mockllm/model",
                log_dir=str(out_dir),
                display="none",
            )
            log = logs[0]
            score_map = {}
            if log.results and log.results.scores:
                for sc in log.results.scores:
                    score_map[sc.name] = {k: round(float(m.value), 4) for k, m in sc.metrics.items()}
            sample_count = len(log.samples or [])
            eval_path = Path(log.location)
            clean_name = out_dir / f"{corpus}_{arm}.eval"
            if eval_path.exists() and eval_path != clean_name:
                if clean_name.exists():
                    clean_name.unlink()
                eval_path.rename(clean_name)
                eval_path = clean_name
            inspect_runs.append(
                {
                    "corpus": corpus,
                    "arm": arm,
                    "status": str(log.status),
                    "samples": sample_count,
                    "eval_file": eval_path.name,
                    "scores": score_map,
                }
            )
            print(f"[OK] Inspect .eval: {eval_path.name} ({sample_count} samples) -> {score_map}")
    elif not args.skip_inspect:
        print("[SKIP] inspect-ai not installed; skipping .eval export (install with pip install -e .[inspect]).")

    summary = {
        "schema": "judge-trap-inspect-summary/v1",
        "decoy_oracle": decoy_report,
        "causal_audit": causal_report,
        "inspect_runs": inspect_runs,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
