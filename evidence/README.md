# Experiment Evidence and Manifests

Large working artifacts live under `outputs/`, which is gitignored. The final EFF-001
result also has a compact tracked public bundle under `evidence/public/` and a complete
raw archive inventory under `evidence/raw/`.

The complete 946-file raw archive is public on Zenodo as
[version 1.0.0](https://doi.org/10.5281/zenodo.21854125). Its SHA-256 and per-file
inventory are recorded in `evidence/raw/manifest.json`.

Run `make verify-result` to validate 150 cells and 3,600 compact rollout outcomes,
recompute the registered AUC and crossed-factor interval, and rebuild the result tables
and figures. This path does not train a policy or access a locked split.

## Sidecar naming

For a primary output like `outputs/pickup_trials.jsonl`, the manifest is:

```text
outputs/pickup_trials.manifest.json
```

Scripts that write a single summary JSON use the same pattern, for example
`outputs/action_replay_tool_axis_summary.manifest.json`.

## What a manifest records

Each manifest uses format `svla_experiment_manifest_v1` and includes:

- UTC timestamp of the run
- Exact command and arguments
- Git commit SHA and whether the working tree was dirty
- SHA-256 of the working-tree diff when dirty
- Paths and SHA-256 identities of untracked files when present
- Python, MuJoCo, NumPy, and SciPy versions
- SHA-256 hashes of tracked source and asset files
- Pickup controller limits and physics gate constants
- Random or training seeds used by the script
- SHA-256 hashes of generated output files listed in the manifest

## Covered scripts

- `scripts/run_pickup_trials.py`
- `scripts/run_pick_place_trials.py`
- `scripts/validate_action_replay.py`
- `scripts/validate_task_robustness.py`
- `scripts/train_state_bc.py`

## How to audit an ignored output

1. Locate the sidecar manifest beside the artifact, for example
   `outputs/state_bc/state_bc_summary.manifest.json`.
2. Confirm `output_files` contains the artifact path and matching SHA-256.
3. Compare `source_hashes`, `controller_limits`, and `physics_gate_constants` against
   the code revision you expect.
4. Use `git_commit_sha`, `git_diff_sha256`, and `git_untracked_files` together. A matching
   tracked diff is not sufficient when experiment code or config is untracked.

## Phase-5 protocol-v2 records

Small tracked evidence records point to the ignored raw artifacts and freeze the conclusions:

- `evidence/phase5_v2_model_selection.json` records validation candidates, the shared
  selected temporal contract, and the final-access policy.
- `evidence/phase5_v2_final_results.json` records raw and guarded final metrics, verifies
  matching source identity and byte-identical models, and keeps shielded evidence separate.
- `evidence/phase5_causal_synthesis.json` freezes the 2026-07-14 pickup rescue chapter
  closeout: source artifact SHA-256 hashes, decisive probe ruled-out/not-ruled-out claims,
  the selected fair hybrid comparison contract, and the ordered next program
  (efficiency → pick-place → second controller). Documentation-only; no final access.
- `evidence/state_bc_efficiency_curve_registration.json` preregisters EFF-001 (nested
  demo ladders, 150-fit matrix, development + locked_evaluation splits, endpoints, and
  primary command). This file is the pre-result registration record. Independent review
  passed on 2026-07-15. Companion compact dry-run matrix:
  `evidence/state_bc_efficiency_curve_matrix_dry_run.json`.
- `evidence/state_bc_efficiency_curve_results.json` is the final EFF-001 result record.
  The complete development primary curve passed the 150-cell and 3,600-rollout integrity
  gate. Joint normalized AUC was 0.624306. EE normalized AUC was 0.370139. The paired
  joint-minus-EE difference was 0.254167 with a crossed-factor 95% interval of
  [0.148958, 0.353125]. Locked evaluation and protocol-v2 final were not accessed.
  The compact rollout record is tracked in `evidence/public/eff-001-records.json.gz`.
  The full 946-file raw record is indexed in `evidence/raw/manifest.json` and packaged
  on Zenodo at DOI `10.5281/zenodo.21854125`.

The raw selected-policy result is the learned-policy ladder. The guarded result is a
`shielded_policy=true` diagnostic and must never replace or be blended with raw BC. The
4001+ `state_bc_physics_audit_final` grid is historical; protocol-v2 final uses trial IDs
7001+ and five model seeds.

The current source-matched scripted/replay/readiness bundle is
`outputs/phase5_baseline_final/phase5_baseline_v2_aggregate.json`. Its component manifests
must report consistent working-tree identity and verified output hashes; it does not prove
learned-policy, vision, or hardware readiness.

Re-hash any file with:

```bash
shasum -a 256 path/to/file
```

Compare that digest to the manifest entry.
