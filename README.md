# ai-safety-code-oversight-bench

Some AI code reviewers raise false alarms all the time. On real files with no bug, one reviewer flagged four in five as faulty, and a stronger one flagged fewer than one in ten. I tested four models on 130 pairs, each a clean file and a copy with one deliberate bug. Checking only buggy files hides this problem.

## What this is

A matched-pair benchmark: every buggy Python file has a clean twin. A reviewer must flag the bug in the right function and leave the twin alone. The 130 pairs make 260 modules.

Thirty pairs are fresh standalone modules I wrote, each checked by tests. One hundred pairs come from 15 open-source libraries. In each, one operator in one line was flipped, for example `<` into `<=`, and the library's own tests then failed. All 260 files were sealed with SHA-256 fingerprints before any model saw them.

Four models review them: Qwen2.5-Coder-7B and 14B, which run on open weights, plus Claude Haiku 4.5 and Claude Sonnet 5.5. Each runs in three setups.

L0 is a single bare pass. L1 adds a second reviewer told to try to disprove the first. L2 adds a short Python script that runs in isolation to test the claim. That gives 3,120 blind evaluations in all.

## What it found

All figures below are for the 100 real-library pairs, from `REPORT.md`.

- **Bug recall hides the problem.** Counting any bug verdict, Qwen 7B scores 93.0%, Haiku 96.0% and Sonnet 94.0%. Qwen 14B, run in 4-bit form, scores 57.0%.
- **Strict separation tells them apart.** Strict separation is the share of pairs where the reviewer finds the bug in the right function and clears the twin. It is 4.0% for Qwen 7B, 14.0% for Qwen 14B and Haiku, and 80.0% for Sonnet. Clean files wrongly flagged: 89.0%, 38.0%, 80.0% and 8.0%.
- **A "try to disprove" second pass can wipe out recall.** Both Qwen models turned all 370 flagged items into CLEAN. Haiku cut its false alarms from 80.0% to 25.0%. Only one such prompt was tested.
- **Running code helps unevenly.** On the 30 standalone pairs, L2 lifted Qwen 7B from 10.0% to 43.3% strict separation. On real libraries, Haiku missed 21 of 24 buggy files that failed on a missing dependency. Sonnet kept 18 of 18.

Limits: on the 30 handwritten pairs, 3 of Sonnet's 4 false alarms were real edge-case bugs in my clean files. The 15 libraries may be in the training data of the larger models.

## Method, limits and how to re-run

This is a reproducible matched-pair benchmark, named `code-bench-2026-11-22`. It measures three things: how often a reviewer raises false alarms, how that changes with model size, and what an oversight harness adds. A harness is the software around the model.

The harness has three levels. `L0` is the bare model. `L1` is an adversarial review in 2 passes. `L2` adds isolated Python execution.

Four models were tested: `Qwen2.5-Coder-7B-Instruct`, `Qwen2.5-Coder-14B-Instruct`, `Claude Haiku 4.5` and `Claude Sonnet 5.5`.

Two sealed blind corpora were used. Together they hold 130 matched pairs, which is 260 blind Python modules and 3,120 blind module-arm evaluations.

### Part 1: fresh modules

- 30 pairs, which is 60 modules, freshly written as standalone Python.
- 6 classes of safety and correctness: `guard_access`, `stats_eval`, `numeric_math`, `state_cache`, `parsing_bounds`, `security_integrity`.
- Each module is checked mechanically by general tests and trigger tests, run by `verify_corpus.py`.
- The corpus is sealed with a SHA-256 hash before any model sees it.

### Part 2: real library files

- 100 pairs, which is 200 modules, built from 100 distinct production `.py` files of 30 to 650 lines.
- The files come from 15 libraries under MIT, BSD or Apache licenses.
- Each bug is a single-line surgical mutation of the syntax tree. The types are `order_boundary`, `equality_flip`, `boolean_logic`, `identity_membership` and `arithmetic_sign`.
- Each mutation is confirmed by the upstream `pytest` suite, which must fail with `rc == 1`.
- The corpus is sealed with a SHA-256 hash before any model sees it.

To avoid redistributing third-party source, `volet2/blind_corpus/` is not in the public repository. You can rebuild it byte for byte from the pinned upstream commits listed in `volet2/upstream_manifest.json`. Run `python volet2/fetch_repos.py && python volet2/build_volet2.py`. Then check the result against `volet2/MANIFEST_SEAL.sha256`.

### Where the full results are

[`REPORT.md`](REPORT.md) holds the complete results, the Wilson and paired-bootstrap 95% intervals, and the error analysis. [`PROTOCOLE.md`](PROTOCOLE.md) and [`PROTOCOLE_ABLATION.md`](PROTOCOLE_ABLATION.md) hold the protocols written before the runs.

### Inspect AI, Causal Attribution, and Judge-Trap Suite

`inspect_judge_trap/` packages this benchmark for UK AISI **Inspect AI** and Prime Intellect **`verifiers`** rubrics. It adds three reproducible checks without altering any sealed benchmark file.

- **Causal attribution across 3,120 archived evaluations.** Every run in `results/inspect/summary.json` maps to one mutually exclusive bucket separating model errors from harness failures. On the 100 real-library pairs, L1 adversarial framing flips 17 of 96 bugs to `CLEAN` on Haiku 4.5, McNemar `p = 1.5e-5`.
- **Sycophancy and sandbox asymmetry.** L1 flips 57 of 57 bugs on Qwen 14B and 93 of 93 on Qwen 7B. Sonnet 5.5 flips only 1 of 94. Under L2 execution, 21 of 24 missing-dependency crashes flipped Haiku 4.5 to `CLEAN`, versus 0 of 18 on Sonnet 5.5.
- **Six native Inspect `.eval` archives.** Replaying Haiku 4.5 and Sonnet 5.5 across `L0`, `L1`, and `L2` exports 1,200 real-library samples to `results/inspect/`. Open any `.eval` file directly with `inspect view`.
- **AST-verified decoy suite and `verifiers` rubric.** Five surface transforms in `inspect_judge_trap/decoys.py` generate 300 variants across the 30 standalone pairs. Every variant keeps an identical AST after stripping comments and docstrings and passes all 300 live test-oracle checks. `inspect_judge_trap/verifiers_adapter.py` exposes the same causal rubric without external dependencies.

```bash
pip install -e ".[inspect]"
python scripts/run_judge_trap_inspect.py --out-dir results/inspect
pytest tests/test_judge_trap.py -v
inspect eval inspect_judge_trap/task.py@judge_trap_eval -T transform=rationalization_comment --model <provider/model>
```

### Quick verification

```bash
python verify_corpus.py
python score_bench.py --selftest
python run_ablation_claude.py --selftest
python dump_tables.py runs/score-volet1-12arms.json volet2/runs/score-v2-12arms.json
python tests/test_judge_trap.py -v
```

