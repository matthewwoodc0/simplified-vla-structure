# 2026-07-29 - EFF-001 Finalizer Preflight

## Plain-English Summary

This change adds the final result command for EFF-001. The command reads a completed
development primary run. It checks the run before it writes any scientific result.

The command does not train a policy. It does not run a rollout. It does not change a
completed cell. It does not access locked evaluation or the protocol-v2 final holdout.

The EFF-001 primary curve has not run at the time of this report. The project is not yet
complete.

## What To Review

- [ ] `analysis/efficiency_finalizer.py`: review the integrity gate, statistics, Markdown,
  CSV, SVG, and artifact-index logic.
- [ ] `scripts/finalize_state_bc_efficiency_curve.py`: review the command arguments and
  failure behavior.
- [ ] `tests/test_efficiency_finalizer.py`: review the valid 150-cell fixture and every
  required rejection case.
- [ ] Full test result: 205 tests passed with macOS graphics access.

## Implementation Details

The finalizer requires the complete registered matrix:

- five budgets: 6, 12, 18, 24, and 30;
- three ladders: L0, L1, and L2;
- five model seeds: 0 to 4;
- two action spaces;
- 150 unique cells;
- 24 development trials per cell;
- 3,600 total rollouts;
- 300 epochs per cell.

The integrity gate checks these items:

- every cell matches the registered matrix identity;
- every cell uses `primary-curve` and `development`;
- no cell or trial has a smoke label;
- no evaluation limit is present;
- the protocol and recipe hashes match the registration;
- paired action spaces use the same demos and evaluation trials;
- all cells use one execution-source identity;
- model descriptors, model components, demo files, and trial files exist;
- stored demo, model, and trial hashes match;
- each trial file has 24 rows and the exact registered trial IDs;
- the execution manifest records a clean worktree;
- the execution manifest does not claim locked access.

The gate can prove that the analyzed run uses only the development split. It cannot prove
that no unrelated file was created elsewhere.

After the gate passes, the finalizer writes:

- `efficiency_analysis.json`;
- `efficiency_results.md`;
- `efficiency_curve.csv`;
- `efficiency_integrity_report.json`;
- `artifact_index.json`;
- six dependency-free SVG figures.

The primary result uses the existing registered analysis functions. It computes normalized
AUC for each ladder and model-seed pair. It computes the joint-minus-EE contrast. It uses a
10,000-replicate crossed-factor paired bootstrap. It resamples ladder IDs and model seeds
as separate factors.

## Evidence And Verification

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_efficiency_finalizer.py tests/test_efficiency_protocol.py -q
```

- Result: 37 tests passed.
- Output artifact: terminal test record.
- What this proves: the finalizer accepts a valid synthetic 150-cell matrix. It rejects
  missing cells, duplicate cells, wrong budgets, wrong splits, smoke data, wrong epochs,
  wrong trial counts, demo mismatch, source mismatch, and changed model or trial files.
  It also writes byte-identical results on repeated runs.
- What this does not prove: the real EFF-001 primary run is complete or valid.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

- Result in the restricted shell: 197 passed and 8 camera tests failed with
  `invalid CoreGraphics connection`.
- Output artifact: terminal test record.
- What this proves: non-camera tests passed in the restricted shell.
- What this does not prove: camera rendering works without a macOS graphics connection.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

- Result with macOS graphics access: 205 tests passed in 110.70 seconds.
- Output artifact: terminal test record.
- What this proves: the full current test suite passes in the required graphics
  environment.
- What this does not prove: EFF-001 efficacy or project completion.

## Demo Videos / Visual Artifacts

No policy video was created. This change creates SVG result figures only after a valid
primary run. Video work remains optional and cannot block project closure.

## Decisions Made

- Decision: keep the finalizer separate from the scientific runner.
  Reason: analysis must not train, evaluate, replace, or change a cell.
- Decision: use the Python standard library for SVG output.
  Reason: Matplotlib, Pandas, and Seaborn are not installed. They are not required.
- Decision: verify raw demo, model, component, and trial files.
  Reason: a valid summary is not enough when a referenced raw artifact is missing or
  changed.
- Decision: write only a failed integrity report when the gate fails.
  Reason: an incomplete or invalid run must not produce scientific result files.

## Risks And Limitations

- Risk or limitation: the finalizer depends on the current cell artifact contract.
  Why it matters: a future artifact format needs a separately reviewed compatibility
  change.
- Risk or limitation: the execution manifest stores one Git commit and one source identity
  for the complete runner process.
  Why it matters: the worktree must stay clean for the full run. A code change during the
  run invalidates resume into the same output root.
- Risk or limitation: raw outputs have one local copy unless the user provides an external
  backup destination.
  Why it matters: the tracked result record will preserve compact evidence, but it cannot
  replace all local models and trial logs.

## Action Items

- [ ] Review and commit the finalizer infrastructure.
- [ ] Confirm a clean worktree and enough free storage.
- [ ] Run the complete registered EFF-001 development primary curve.
- [ ] Run this finalizer only after all 150 cells finish.
- [ ] Independently recompute the primary AUC values after the gate passes.

## Files Changed

- `analysis/efficiency_finalizer.py` - integrity gate and deterministic result generation.
- `scripts/finalize_state_bc_efficiency_curve.py` - read-only finalization command.
- `tests/test_efficiency_finalizer.py` - integrity and determinism tests.
- `reports/2026-07-29-eff-001-finalizer-preflight.md` - this review report.

## Current Verdict

`READY_FOR_PRIMARY_CURVE` after final review and commit. The EFF-001 primary curve has not
run. Locked evaluation and the protocol-v2 final holdout remain closed.
