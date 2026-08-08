# SO-101 Action-Space Benchmark

[![Headless verification](https://github.com/matthewwoodc0/simplified-vla-structure/actions/workflows/ci.yml/badge.svg)](https://github.com/matthewwoodc0/simplified-vla-structure/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Evidence: CC BY 4.0](https://img.shields.io/badge/evidence-CC%20BY%204.0-lightgrey.svg)](evidence/LICENSE.md)
[![Raw evidence DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21854125.svg)](https://doi.org/10.5281/zenodo.21854125)

A registered MuJoCo study of how robot action representation affects
demonstration efficiency in behavioral cloning.

## Research Abstract

**What was tested?** This study compared two policy outputs on the same simulated SO-101
pickup task. A `joint_delta` policy predicted joint changes. An `ee_tool_delta` policy
predicted end-effector translation and tool-axis rotation, which a damped-least-squares
controller converted to joint motion. Both used the same observations, demonstrations,
policy family, training recipe, task, and strict success gates.

**Why might controller-mediated actions help?** A controller can absorb inverse
kinematics, reachability checks, target clipping, smoothing, and joint-limit handling.
This can reduce the burden on a learned policy. It can also hide useful structure or add
controller constraints. The advantage is therefore an empirical question.

**What experiment was run?** EFF-001 used five demonstration budgets, three nested
dataset ladders, five model seeds, and two paired action spaces. The registered development
matrix contained 150 trained policies and 3,600 closed-loop rollouts. The analysis used
normalized success AUC and a 10,000-replicate crossed-factor paired bootstrap over dataset
ladders and model seeds.

**What was the result?** Across five demonstration budgets, three nested dataset ladders,
and five model seeds, joint-delta policies achieved a normalized success AUC of **0.624**,
compared with **0.370** for end-effector tool-delta policies. The paired difference was
**0.254** with a crossed-factor 95% interval of **[0.149, 0.353]**. All 15 paired AUC units
favored joint-delta.

**What does the result not prove?** This result applies only to the registered MuJoCo
pickup design, SO-101 model, controller integration, state-based policy family, and
development split. It does not show that joint actions are universally better. It does not
measure hardware behavior. It does not evaluate a vision policy, language conditioning, or
a VLA. The locked evaluation and protocol-v2 final holdout were not accessed.

![EFF-001 mean success rate against demonstration count](docs/assets/eff001-success-curve.svg)

The mean gap is small at six demonstrations and becomes clear at larger budgets. The
curves are not monotonic, which is one reason the registered endpoint used normalized AUC
instead of one selected budget.

![Matched EFF-001 joint success and end-effector failure](docs/assets/eff001-policy-comparison.gif)

The clips use the same EFF-001 cell key and trial: 30 demonstrations, ladder L2, model seed
0, trial 9001. The joint-delta policy succeeds. The end-effector tool-delta policy fails the
event-order gate. The EE clip is accelerated to fit the comparison. Open the full
[joint rollout](docs/assets/eff001-joint-success.mp4) or
[end-effector rollout](docs/assets/eff001-ee-failure.mp4).

```mermaid
flowchart LR
    O["State observation"] --> P["Behavioral-cloning policy"]
    P --> J["Joint-delta adapter"]
    P --> E["EE tool-delta adapter"]
    J --> M["MuJoCo SO-101"]
    E --> C["DLS Cartesian controller"]
    C --> M
    M --> G["Event order + physics gates"]
```

## Result At A Glance

| Demonstrations | Joint-delta success | EE tool-delta success | Joint minus EE |
|---:|---:|---:|---:|
| 6 | 8.6% | 6.7% | +1.9 points |
| 12 | 63.9% | 40.6% | +23.3 points |
| 18 | 69.7% | 43.1% | +26.7 points |
| 24 | 76.4% | 38.6% | +37.8 points |
| 30 | 70.8% | 45.0% | +25.8 points |

The strict pickup gate requires collision-free approach, correct close-contact-lift order,
physical sanity, contact, lift, and retention. Train loss alone is not a result.

## Reproduce The Result In One Command

You do not need to rerun 3,600 rollouts.

```bash
git clone https://github.com/matthewwoodc0/simplified-vla-structure.git
cd simplified-vla-structure
make verify-result
```

This command creates `.venv` if needed and installs only NumPy. It then:

1. checks the compact evidence SHA-256;
2. checks the frozen protocol and recipe identity;
3. verifies all 150 cells, 75 action-space pairs, and 3,600 rollout outcomes;
4. rejects smoke data, locked-split claims, trial mismatch, and matrix contamination;
5. recomputes both AUC values and the crossed-factor interval; and
6. rebuilds the result tables and six SVG figures in
   `outputs/public_result_verification/`.

Expected output:

```text
PASS: EFF-001 compact evidence is complete and internally consistent.
PASS: 150 cells, 75 paired cell keys, and 3,600 rollouts verified.
RESULT: joint AUC 0.624306; EE AUC 0.370139; difference 0.254167; 95% interval [0.148958, 0.353125].
```

The tracked bundle is [65 KB of compressed records](evidence/public/eff-001-records.json.gz),
not a prewritten conclusion. The verifier recomputes each cell rate from the rollout
records before it computes the primary endpoint. See the
[public evidence guide](evidence/public/README.md) and
[machine-readable result record](evidence/state_bc_efficiency_curve_results.json).

## Run A Fast Closed-Loop Smoke Test

```bash
make smoke
```

This command creates the smallest paired training subset, trains one tiny policy for each
action space for two epochs, and runs three closed-loop trials per policy. The output is
under `outputs/reproduction_smoke/`. It confirms that data generation, training, model
loading, action execution, and MuJoCo rollout evaluation work together. It is marked
`non_efficacy_smoke=true` and cannot be used as EFF-001 evidence.

For the interactive simulator on macOS:

```bash
make setup
bash scripts/run_mujoco_gui.sh
```

## Complete Experiment

The complete registered development run used 150 training cells and 3,600 rollouts. The
recorded serial work was about **2.9 hours** of training plus rollout time and produced
about **1.2 GB** of artifacts on the author's Mac. Hardware will change the wall time.

The project is closed. Do not rerun EFF-001 as a routine check. If you need to audit the
original execution command, protocol, or stop rules, read the
[closeout report](reports/2026-07-29-eff-001-project-closeout.md),
[registration](evidence/state_bc_efficiency_curve_registration.json), and
[protocol](configs/state_bc_efficiency_protocol_v1.json). A new scientific comparison
needs a new study ID and registration.

## Evidence And Provenance

| Evidence level | Location | Purpose |
|---|---|---|
| Compact rollout records | [`evidence/public/`](evidence/public/) | Fast public result verification |
| Frozen result record | [`evidence/state_bc_efficiency_curve_results.json`](evidence/state_bc_efficiency_curve_results.json) | Headline values, scope, and provenance |
| Raw archive | [Zenodo DOI 10.5281/zenodo.21854125](https://doi.org/10.5281/zenodo.21854125) | Durable copy of all 946 raw files |
| Raw archive inventory | [`evidence/raw/manifest.json`](evidence/raw/manifest.json) | File hashes, archive hash, and Zenodo identity |
| Experiment report | [`reports/2026-07-29-eff-001-project-closeout.md`](reports/2026-07-29-eff-001-project-closeout.md) | Full audit trail and limitations |
| Detailed findings | [`RESULTS.md`](RESULTS.md) | Earlier evidence ladder and failure analysis |

The raw EFF-001 archive contains 946 files, 1.30 GB uncompressed and 947 MB compressed.
Its SHA-256 is
`24e6b1e7e28ba6bfa97d8bed11668d3730bc9655a1bdc04607e1c8a587f735f1`.
The public archive is preserved on Zenodo as
[version 1.0.0](https://doi.org/10.5281/zenodo.21854125). Zenodo reports MD5
`ba9d90e8481f501dcb77bf73a5a861ab` for the uploaded file.

## What Is In The Repository

```text
assets/                  SO-101 and pickup-scene MuJoCo models
src/svla/controller.py   damped-least-squares Cartesian controller
src/svla/action_spaces.py paired joint and end-effector action adapters
src/svla/pickup_task.py  closed-loop task, telemetry, and strict success gates
src/svla/state_bc.py     NumPy behavioral-cloning policy family
src/svla/efficiency/     frozen EFF-001 protocol contracts
analysis/                read-only AUC, bootstrap, and result generation
scripts/                 demos, training, rendering, verification, and packaging
tests/                   unit, contract, integrity, and closed-loop tests
evidence/                compact tracked research records and archive hashes
reports/                 audit reports for major research changes
```

The repository also contains completed controller, scripted pickup, pick-and-place, and
fixed-camera RGB data infrastructure. It does not contain a trained vision policy or VLA.
The historical Python package name `svla` remains for compatibility. The public project
name describes the result more accurately.

## Experimental Controls

- One frozen action-space comparison changed only the executable policy output.
- Demonstration subsets were nested within three registered ladders.
- Joint and EE cells used identical ordered demo IDs and evaluation trial IDs.
- The primary endpoint was registered before the full curve ran.
- The finalizer failed closed on missing cells, hash mismatch, smoke contamination, or
  locked-split claims.
- The uncertainty calculation resampled ladders and model seeds as crossed factors. It did
  not treat 15 correlated ladder-by-seed units as independent samples.
- The compact verifier and CI reproduce the result without model weights.

## CI, Citation, And License

GitHub Actions runs the complete headless test suite and `make verify-result` logic on each
push and pull request. The reproduced result files are uploaded as a CI artifact.

Use [`CITATION.cff`](CITATION.cff) to cite the software and evidence. The original code is
MIT licensed. The compact and raw EFF-001 evidence uses CC BY 4.0. The third-party SO-ARM100
model under `assets/trs_so_arm100/` keeps its Apache 2.0 license. See [`NOTICE`](NOTICE).

## Honest Project Status

**Complete.** EFF-001 is confirmed and the repository is the project record. The locked
evaluation and protocol-v2 final holdout remain closed. Vision-conditioned BC, language,
VLA training, hardware validation, controller replication, and learned pick-and-place were
not part of this result.
