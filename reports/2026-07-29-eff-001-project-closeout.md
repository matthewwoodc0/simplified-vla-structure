# 2026-07-29 - Simplified VLA Project Closeout

## Executive Verdict

**PROJECT COMPLETE.**

EFF-001 gives clear within-design evidence that `joint_delta` had higher demonstration
efficiency than `ee_tool_delta` in this system.

| Primary result | Value |
|---|---:|
| Mean joint normalized AUC | 0.624306 |
| Mean EE normalized AUC | 0.370139 |
| Mean joint-minus-EE AUC | 0.254167 |
| Crossed-factor paired 95% interval | [0.148958, 0.353125] |

The interval excludes zero. All 15 ladder-by-seed AUC differences favored joint actions.
The result passed the registered 150-cell and 3,600-rollout integrity gate. A separate
implementation recomputed the AUC values and interval from the cell summaries. The largest
absolute numeric difference between the two paths was `5.55e-17`.

This is a result for one simulated task and one fixed design. It is not a universal ranking
of robot action spaces.

## Plain-English Summary

This project tested a narrow robot-learning question. It asked whether a policy learns more
efficiently from joint-delta actions or from end-effector tool-delta actions.

The controller-first order was necessary. The project first built and checked the robot
controller, task, scripted demonstrations, action labels, and state-based policy. This
order separated simulator defects, controller limits, and learned-policy failures.

The project built a MuJoCo SO-101 arm, a damped-least-squares controller, two action
adapters, a pickup task, strict event-order and physical-sanity gates, scripted
demonstrations, action-label replay, state-based behavioral cloning, experiment manifests,
and fixed-camera RGB data plumbing.

Earlier work showed that both scripted pickup and action-label replay worked. Raw learned
policies were weak. Later validation improved both policies but did not remove the joint
advantage. EFF-001 added the missing demonstration-efficiency result across five data
budgets, three demo ladders, and five model seeds.

Joint AUC was higher than EE AUC. The difference was already small and positive at six
demos. It became larger at 12, 18, 24, and 30 demos. The largest per-budget difference was
at 24 demos. Both policies were poor at six demos. This does not change the primary AUC
conclusion.

The pickup rescue program stays closed. More gain, gripper, loss, label, match, cap, or FSM
tuning is not justified in this project. Locked evaluation was not needed for closure.
Learned pick-place, controller replication, vision policy work, and VLA work are separate
future projects. This repository is now frozen as a completed research prototype.

## What To Review

- [ ] [`evidence/state_bc_efficiency_curve_results.json`](../evidence/state_bc_efficiency_curve_results.json):
  tracked result, hashes, all paired AUC units, secondary metrics, and limitations.
- [ ] [Final analysis JSON](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_analysis.json>):
  complete local analysis.
- [ ] [Integrity report](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_integrity_report.json>):
  150-cell and 3,600-rollout gate.
- [ ] [Independent recomputation](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/independent_primary_recompute.json>):
  second calculation path.
- [ ] [Result tables](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_results.md>):
  local Markdown summary.
- [ ] The six linked SVG figures in the qualitative evidence section.

## Original Research Question

Under one MuJoCo pickup task, one DLS controller integration, and one fixed
behavioral-cloning family, does joint-delta or end-effector-tool-delta show better
demonstration efficiency?

This project is a controller-first robot-learning research prototype. It is not a completed
VLA product.

## System Completed

- SO-101 arm and pickup scene in MuJoCo.
- Damped-least-squares Cartesian controller.
- `joint_delta` and `ee_tool_delta` action adapters.
- Pickup evaluator with strict event-order and physical-sanity gates.
- Scripted pickup and pick-place demonstrations.
- Executable action-label replay for both action spaces.
- State-based behavioral cloning and hybrid NN-gripper plus MLP-arm policy.
- Fixed-camera RGB capture and dataset plumbing.
- Protocol, source, model, trial, and run provenance records.
- Deterministic EFF-001 finalizer with a fail-closed integrity gate.
- Dependency-free CSV, Markdown, JSON, and SVG result artifacts.

## Evidence Ladder

| Evidence layer | Joint | EE | Meaning |
|---|---:|---:|---|
| Scripted pickup expert | 36/36 shared | 36/36 shared | The task is executable in the declared envelope. |
| Pickup policy-label replay | 18/18 | 18/18 | The recorded action labels are executable. |
| Protocol-v2 raw learned result | 51/120 | 28/120 | Both raw policies were weak; joint was higher. |
| Best frozen validation family | 97/120 | 62/120 | Hybrid A1 improved both policies; final stayed closed. |
| EFF-001 development result | AUC 0.624306 | AUC 0.370139 | Joint had higher registered demonstration efficiency. |

These layers answer different questions. Scripted execution and replay do not count as
learned-policy success. Validation does not replace raw final evidence. EFF-001 uses its
own development split and does not access locked evaluation or protocol-v2 final.

## EFF-001 Method

- Demo budgets: 6, 12, 18, 24, and 30.
- Demo ladders: three immutable nested ladders, L0 to L2.
- Model seeds: 0 to 4.
- Action spaces: `joint_delta` and `ee_tool_delta`.
- Total cells: 150.
- Development trials: 24 per cell.
- Total rollouts: 3,600.
- Policy: hybrid nearest-neighbor gripper plus MLP arm, compositor A1.
- Loss: `global_gripper`.
- Nearest-neighbor match: `historical`.
- Temporal features: `legacy_progress_phase`.
- Labels: `policy_labels`.
- Action gain: 1.0.
- MLP: 128 by 128 hidden units, 300 epochs, batch 1024.
- Optimizer settings: learning rate 0.001 and weight decay 0.00001.
- Primary endpoint: normalized AUC of success rate against distinct demo count.
- Paired contrast: joint AUC minus EE AUC.
- Uncertainty: 10,000-replicate crossed-factor paired bootstrap.
- Resampling: ladder IDs and model seeds were sampled as separate factors.
- Evaluation: development only.
- Locked evaluation: not accessed.
- Protocol-v2 final: not accessed.

The 15 ladder-by-seed cells are correlated. The analysis does not treat them as 15
independent samples.

## EFF-001 Results

### Primary AUC

| Action space | Mean normalized AUC |
|---|---:|
| `joint_delta` | 0.624306 |
| `ee_tool_delta` | 0.370139 |
| Joint minus EE | 0.254167 |

Crossed-factor paired 95% interval: **[0.148958, 0.353125]**.

### All Paired AUC Units

| Ladder | Seed | Joint AUC | EE AUC | Joint minus EE |
|---|---:|---:|---:|---:|
| L0 | 0 | 0.791667 | 0.619792 | 0.171875 |
| L0 | 1 | 0.708333 | 0.385417 | 0.322917 |
| L0 | 2 | 0.546875 | 0.364583 | 0.182292 |
| L0 | 3 | 0.750000 | 0.364583 | 0.385417 |
| L0 | 4 | 0.807292 | 0.312500 | 0.494792 |
| L1 | 0 | 0.843750 | 0.500000 | 0.343750 |
| L1 | 1 | 0.578125 | 0.250000 | 0.328125 |
| L1 | 2 | 0.447917 | 0.401042 | 0.046875 |
| L1 | 3 | 0.604167 | 0.375000 | 0.229167 |
| L1 | 4 | 0.708333 | 0.380208 | 0.328125 |
| L2 | 0 | 0.651042 | 0.369792 | 0.281250 |
| L2 | 1 | 0.317708 | 0.213542 | 0.104167 |
| L2 | 2 | 0.395833 | 0.354167 | 0.041667 |
| L2 | 3 | 0.572917 | 0.328125 | 0.244792 |
| L2 | 4 | 0.640625 | 0.333333 | 0.307292 |

All 15 differences were positive. Their range was 0.041667 to 0.494792. This spread shows
meaningful ladder and seed variation even though the primary direction was consistent.

### Success, Event Order, And Physical Sanity By Budget

| Demos | Joint success | EE success | Joint minus EE | Joint / EE event order | Joint / EE physical sanity |
|---:|---:|---:|---:|---:|---:|
| 6 | 0.0861 | 0.0667 | 0.0194 | 0.1556 / 0.1583 | 0.3111 / 0.2889 |
| 12 | 0.6389 | 0.4056 | 0.2333 | 0.7417 / 0.5667 | 0.6889 / 0.5139 |
| 18 | 0.6972 | 0.4306 | 0.2667 | 0.7556 / 0.5833 | 0.7806 / 0.5111 |
| 24 | 0.7639 | 0.3861 | 0.3778 | 0.8611 / 0.5389 | 0.8417 / 0.4583 |
| 30 | 0.7083 | 0.4500 | 0.2583 | 0.8056 / 0.6111 | 0.7944 / 0.5139 |

The success curves were not monotonic. Joint success fell from 24 to 30 demos. EE success
also varied across budgets. The registered AUC integrates the full observed curve and does
not assume monotonic improvement.

Across all budgets and cells, joint succeeded on 1,042 of 1,800 rollouts. EE succeeded on
626 of 1,800 rollouts.

### Recorded Outcome Categories

| Outcome | Joint count | EE count |
|---|---:|---:|
| Success | 1,042 | 626 |
| Event-order failure | 549 | 845 |
| Contact-dynamics failure | 147 | 238 |
| Grasp-geometry failure | 56 | 70 |
| Gripper or contact-model failure | 6 | 21 |

The main secondary difference was event-order failure. EE had 296 more event-order failures
than joint. EE also had more contact-dynamics failures. These counts describe the learned
closed loop. They do not prove that the controller alone caused the failures.

### Ladder Variation

| Ladder | Joint mean success | EE mean success |
|---|---:|---:|
| L0 | 0.6517 | 0.3767 |
| L1 | 0.5883 | 0.3550 |
| L2 | 0.4967 | 0.3117 |

### Model-Seed Variation

| Seed | Joint mean success | EE mean success |
|---:|---:|---:|
| 0 | 0.7083 | 0.4750 |
| 1 | 0.4944 | 0.2667 |
| 2 | 0.4278 | 0.3528 |
| 3 | 0.5917 | 0.3417 |
| 4 | 0.6722 | 0.3028 |

Both ladder choice and model initialization changed performance. The comparison direction
was consistent in the registered AUC units, but the effect size was not stable.

### Controller-Constraint And Gripper Behavior

| Metric | Joint | EE |
|---|---:|---:|
| Mean joint-limit clipped-step rate | 0.2044 | 0.2067 |
| Mean infeasible-step rate | 0.2044 | 0.1070 |
| Early-close trials | 398 | 458 |
| Reopen events | 0 | 0 |

The hybrid nearest-neighbor gripper kept reopen events at zero. EE still had more
early-close trials. Joint-limit exposure was similar. The lower EE infeasible-step rate did
not produce higher success.

### Data And Compute Cost

| Metric | Joint | EE |
|---|---:|---:|
| Mean supervised timesteps per cell | 28,871.8 | 28,871.8 |
| Mean training time per cell | 31.44 s | 31.50 s |
| Mean rollout time per cell | 28.01 s | 46.01 s |
| Mean full model artifact size | 6.21 MB | 6.19 MB |

Totals:

- 4,330,770 supervised timesteps across all fits.
- 4,720.32 seconds of summed training time.
- 5,551.44 seconds of summed rollout time.
- 929,513,409 bytes of saved model artifacts.
- 710,180,864 bytes maximum recorded process peak memory.

Peak RSS is a process-lifetime maximum. It is not an independent per-cell memory
measurement.

## Result Interpretation

The primary conclusion is direct: joint-delta had higher demonstration efficiency under
the registered design.

At six demos, both policies were weak and their difference was small. At all later budgets,
joint was higher. The 24-demo gap was largest. The 30-demo result did not improve
monotonically for either policy. These curve shapes are secondary. They do not replace the
registered AUC result.

The evidence separates three causes:

- Earlier kilonewton contact forces were simulator contact-model defects. Those defects
  were fixed before EFF-001.
- Broad-domain failures and saturation are task and controller envelope limits.
- EFF-001 event-order, contact, and physical-sanity failures occurred in learned closed
  loop.

The remaining effect of controller integration is uncertain. This project used one DLS
integration. It did not compare an independent controller or a second DLS wrapper.

## Prior Hypotheses And What Was Learned

- Raw observed EE transitions were about 30 times smaller than executable command-scale
  labels and failed replay at 0/18. Raw observed transitions were not a valid replacement
  label contract.
- Lowering the frozen EE action gain from 1.0 to 0.875 or 0.750 collapsed performance.
  Lower constraint exposure did not rescue the policy.
- A privileged oracle gripper FSM did not rescue the learned EE arm. It reduced success
  from 62/120 to 47/120.
- Global gripper weighting improved both action spaces.
- The hybrid nearest-neighbor gripper removed reopening. It did not bring EE to joint
  parity.
- The pickup rescue program was correctly stopped.
- EFF-001 supplied the missing registered efficiency evidence.

## Qualitative Evidence

The finalizer created six deterministic SVG figures:

- [Mean success curve](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/01_success_curve.svg>)
- [Joint-minus-EE difference by budget](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/02_joint_minus_ee_by_budget.svg>)
- [Event-order curve](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/03_event_order_curve.svg>)
- [Physical-sanity curve](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/04_physical_sanity_curve.svg>)
- [Recorded outcome categories](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/05_failure_categories.svg>)
- [Ladder and seed variation](</Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/06_ladder_seed_variation.svg>)

The SVG files passed XML parsing. They are local raw artifacts and are excluded from Git.
Use the finalizer command in the verification section to regenerate them.

No new policy video was created. The existing renderer does not support EFF-001 trial
identities or its 24-trial search window. A renderer extension was optional and was not
allowed to delay project closure. The exact paired trial records remain in the indexed
local raw output.

## Limitations

- One simulated pickup task.
- One SO-101 robot model.
- One DLS controller integration.
- No hardware force calibration.
- Simulation-only force and impulse gates.
- Three demo ladders.
- Five model seeds.
- Correlated nested data subsets.
- One frozen hybrid behavioral-cloning family.
- No learned pick-place result.
- No controller-integration replication.
- No vision-conditioned policy.
- No language or VLA policy.
- No locked confirmation.
- No protocol-v2 final access.
- Local raw artifacts are excluded from Git.
- Raw artifacts have one local copy. No external backup was created.

## Final Scientific Claim

Under the registered EFF-001 design, joint-delta showed higher normalized
demonstration-efficiency AUC than EE-tool-delta. This result applies to the tested MuJoCo
pickup task, DLS controller integration, and frozen hybrid state-BC family. It does not
establish a universal ranking of robot action spaces.

## Project Closure Decision

- EFF-001 is complete and confirmed.
- The pickup rescue program remains closed.
- No further tuning is justified in this project.
- Locked evaluation was not needed for project closure.
- The protocol-v2 final holdout remains closed.
- Learned pick-place, controller replication, vision BC, and VLA work are separate future
  projects.
- No new experiment is the default next action.
- This repository is frozen as a completed research prototype.

## Reproducibility And Artifact Index

| Item | Path or value |
|---|---|
| Scientific execution commit | `310952bba2b7e13ed3e0bb30565a6d6a63748aab` |
| Protocol | `configs/state_bc_efficiency_protocol_v1.json` |
| Protocol SHA-256 | `23c3a6342a55c6f28f309e790faa8b90075b46ea07c15ce1e9a10dc6d73ec066` |
| Recipe hash | `9a7e2da939253479c799230399a8ef723bae50188b40fbb32f70c7d0636ca16e` |
| Raw output root | `/Users/matthewwoodcock/Developer/Simplified VLA Structure/outputs/state_bc_efficiency_curve_primary` |
| Run summary | `outputs/state_bc_efficiency_curve_primary/primary-curve/efficiency_run_summary.json` |
| Analysis | `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_analysis.json` |
| Results Markdown | `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_results.md` |
| CSV | `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_curve.csv` |
| Integrity report | `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/efficiency_integrity_report.json` |
| Independent calculation | `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/independent_primary_recompute.json` |
| Local artifact index | `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/artifact_index.json` |
| Tracked evidence | `evidence/state_bc_efficiency_curve_results.json` |

The local artifact index records paths, sizes, and SHA-256 values for demos, models, model
components, cell records, trial logs, run records, analysis files, and figures. It does not
create a second archive.

## Evidence And Verification

### Starting state

```bash
git status --short --branch
git rev-parse HEAD
git rev-parse origin/main
df -h .
du -sh outputs
```

- Result: clean `main`; `HEAD == origin/main ==
  e307b847c888d4623facd6858bb99ac5f24ab9b5`; 11 GiB free; `outputs/` was 14 GiB.
- Output artifact: terminal record.
- What this proves: the expected baseline and initial storage state matched.
- What this does not prove: future storage use or scientific validity.

### Focused finalizer and protocol tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest \
  tests/test_efficiency_finalizer.py tests/test_efficiency_protocol.py -q
```

- Result: 37 passed.
- Output artifact: terminal record.
- What this proves: valid synthetic 150-cell finalization, required rejection cases, and
  deterministic output.
- What this does not prove: the real run passed.

### Full test suite

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q
```

- Result with macOS graphics access: 205 passed in 144.71 seconds.
- Output artifact: terminal record.
- What this proves: the full repository test suite passes in the required graphics
  environment.
- What this does not prove: the research claim.

### Registered primary run

```bash
PYTHONPATH=src caffeinate -i .venv/bin/python \
  scripts/run_state_bc_efficiency_curve.py \
  --mode primary-curve \
  --protocol configs/state_bc_efficiency_protocol_v1.json \
  --output-dir outputs/state_bc_efficiency_curve_primary \
  --resume
```

- Result: process exited zero; 150 cell manifests; 3,600 trial rows; no error markers.
- Output artifact: `outputs/state_bc_efficiency_curve_primary/`.
- What this proves: the complete registered development matrix executed.
- What this does not prove: integrity or efficacy without the next checks.

### Integrity gate and registered analysis

```bash
PYTHONPATH=src .venv/bin/python scripts/finalize_state_bc_efficiency_curve.py \
  --run-summary \
  outputs/state_bc_efficiency_curve_primary/primary-curve/efficiency_run_summary.json \
  --protocol configs/state_bc_efficiency_protocol_v1.json \
  --registration evidence/state_bc_efficiency_curve_registration.json \
  --output-dir \
  outputs/state_bc_efficiency_curve_primary/primary-curve/analysis
```

- Result: integrity passed; 150 cells; 3,600 rollouts; AUC joint 0.624306; AUC EE
  0.370139; difference 0.254167; interval [0.148958, 0.353125].
- Output artifact: the local analysis directory.
- What this proves: the analyzed run matches the registered development contract and all
  stored raw hashes.
- What this does not prove: that no unrelated file was created elsewhere.

### Independent calculation

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
# Load the 150 cell_summary.json files.
# Compute trapezoidal normalized AUC directly.
# Resample ladder IDs and model seeds as crossed factors.
# Compare with efficiency_analysis.json at tolerance 1e-15.
PY
```

- Result: all five headline values matched; maximum absolute difference `5.55e-17`.
- Output artifact:
  `outputs/state_bc_efficiency_curve_primary/primary-curve/analysis/independent_primary_recompute.json`.
- What this proves: a separate code path reproduces the primary values and interval.
- What this does not prove: universality or hardware behavior.

### Figure validation

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import xml.etree.ElementTree as ET
for path in Path(
    "outputs/state_bc_efficiency_curve_primary/primary-curve/analysis"
).glob("*.svg"):
    ET.parse(path)
PY
```

- Result: six SVG files parsed.
- Output artifact: the six linked figures.
- What this proves: the files are valid XML SVG artifacts.
- What this does not prove: policy behavior in video.

## Decisions Made

- Decision: accept the registered joint-higher AUC conclusion.
  Reason: the paired interval excludes zero and all 15 paired AUC units are positive.
- Decision: keep the claim narrow.
  Reason: the experiment used one task, robot, controller integration, and policy family.
- Decision: omit new videos.
  Reason: renderer support was not a small existing path, and videos were not allowed to
  delay closure.
- Decision: do not access locked evaluation.
  Reason: the complete registered development result is valid and sufficient for this
  bounded project closeout.
- Decision: close the repository research program.
  Reason: the requested final experiment is complete, verified, documented, and preserved.

## Risks And Remaining Gaps

- Raw artifacts have no external backup.
  The tracked evidence preserves the main result and provenance, but not every model or
  trial row.
- The result does not isolate controller integration as a causal moderator.
  A controller replication would be a separate future project.
- Both policies were weak at six demos.
  The relative AUC result does not make either policy a deployable system.
- There is no hardware result.
  MuJoCo force limits are sanity gates only.

These gaps do not block this project closeout.

## Action Items

- [x] Complete and verify the 150-cell development primary curve.
- [x] Preserve compact tracked evidence and the local raw artifact index.
- [x] Update the project status and close the research program.
- [x] Keep locked evaluation and protocol-v2 final closed.
- [x] Stop without starting another experiment.

Possible learned pick-place, controller replication, vision BC, or VLA work belongs in a
new project. It is not a follow-up action for this repository.

## Files Changed

- `analysis/efficiency_finalizer.py` - fail-closed EFF-001 integrity and analysis logic.
- `scripts/finalize_state_bc_efficiency_curve.py` - read-only finalization command.
- `tests/test_efficiency_finalizer.py` - integrity and deterministic-output tests.
- `evidence/state_bc_efficiency_curve_results.json` - tracked compact result and hashes.
- `evidence/README.md` - result evidence description.
- `researchnotes.md` - EFF-001 confirmed result and project closure.
- `AGENTS.md` - final research verdict and stop state.
- `README.md` - completed-prototype status and narrow final result.
- `RESULTS.md` - final evidence summary and removal of stale next-work language.
- `reports/2026-07-29-eff-001-finalizer-preflight.md` - pre-run finalizer review.
- `reports/2026-07-29-eff-001-project-closeout.md` - this final report.

## Current Verdict

`PROJECT_COMPLETE`

The registered EFF-001 result is valid. Joint-delta had higher demonstration efficiency in
the tested design. The project is documented, preserved, and closed. No new experiment is
the default next action.
