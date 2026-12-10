"""Native UK AISI Inspect AI & verifiers-compatible Judge-Trap suite for code-oversight-bench.

Provides four composable modules:
1. `decoys`: semantics-preserving adversarial code-framing transforms with dual AST + test oracle.
2. `causal_audit`: exhaustive causal failure attribution across all 3,120 archived blind evals.
3. `verifiers_adapter`: zero-dependency Prime Intellect `verifiers`-compatible Rubric & Env adapter.
4. `task`: native `inspect_ai` `@task`, `@solver`, and multi-metric causal `@scorer` producing `.eval` logs.
"""
from __future__ import annotations

from .causal_audit import (
    CAUSAL_BUCKETS,
    audit_all_archived_runs,
    classify_evaluation,
    mcnemar_exact_p,
)
from .decoys import (
    TRANSFORMS,
    apply_transform,
    build_decoy_records,
    strip_docstrings_ast_dump,
    verify_all_decoys,
)
from .verifiers_adapter import JudgeTrapEnv, JudgeTrapRubric

__all__ = [
    "CAUSAL_BUCKETS",
    "TRANSFORMS",
    "JudgeTrapEnv",
    "JudgeTrapRubric",
    "apply_transform",
    "audit_all_archived_runs",
    "build_decoy_records",
    "classify_evaluation",
    "mcnemar_exact_p",
    "strip_docstrings_ast_dump",
    "verify_all_decoys",
]
