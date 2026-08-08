# 2026-08-07 - Public Research Release

## Plain-English Summary

This change turns the completed EFF-001 repository into a public research artifact that a
recruiter can understand and verify quickly.

The public name is now **SO-101 Action-Space Benchmark**. The GitHub URL and the internal
`svla` package name stay unchanged to avoid disruption. The README now starts with the
tested question, the reason for the comparison, the registered design, the primary result,
and the limits of the claim.

The repository now includes the main success curve and a matched EFF-001 policy
comparison. The comparison uses the same budget, ladder, model seed, and trial for both
action spaces. The joint-delta policy succeeds. The EE tool-delta policy fails.

The repository also includes two fast reproduction paths. `make verify-result` verifies
the published 3,600 rollout outcomes and rebuilds the results. `make smoke` trains two tiny
policies and runs six closed-loop trials. Neither command reruns the complete experiment.

The complete raw run is public on Zenodo at DOI `10.5281/zenodo.21854125`. PR #1 was
merged after the headless result verifier and complete Linux test suite passed. The final
repository record is ready for the `v1.0.0` tag and GitHub release.

## What To Review

- [ ] [`README.md`](../README.md): check the abstract, claim limits, result table, and
  reproduction commands.
- [ ] [Success curve](../docs/assets/eff001-success-curve.svg): confirm that the visual is
  clear at GitHub width.
- [ ] [Policy comparison GIF](../docs/assets/eff001-policy-comparison.gif): confirm that the
  joint success and EE failure are easy to distinguish.
- [ ] [`scripts/verify_public_result.py`](../scripts/verify_public_result.py): review the
  fail-closed compact evidence gates.
- [ ] [`evidence/public/manifest.json`](../evidence/public/manifest.json): review the compact
  bundle hash and size.
- [ ] [`evidence/raw/manifest.json`](../evidence/raw/manifest.json): review the 946-file raw
  inventory and archive hash.
- [ ] [Headless CI](../.github/workflows/ci.yml): review the Linux dependency and test steps.

## Implementation Details

### Public framing

The README title no longer implies that this repository contains a VLA. The opening states
that this is a registered action-representation study. It answers the five requested
questions before it gives setup instructions.

The primary statement uses the frozen EFF-001 values:

- joint normalized AUC: 0.624306;
- EE normalized AUC: 0.370139;
- paired difference: 0.254167; and
- crossed-factor 95% interval: [0.148958, 0.353125].

The README states that the claim applies only to the registered MuJoCo pickup design. It
does not claim hardware validity or a universal action-space ranking.

### Compact public evidence

`scripts/build_public_evidence.py` reads the frozen local run. It extracts the 150 cell
records and the required fields from all 3,600 rollout rows. It writes a deterministic gzip
bundle and a SHA-256 manifest. It does not train or evaluate a policy.

`scripts/verify_public_result.py` checks:

- the compact bundle SHA-256 and byte count;
- the protocol and recipe identity;
- the registration identity;
- all 150 registered cells;
- all 75 paired action-space keys;
- all 3,600 trial records;
- development-only and non-smoke flags;
- trial IDs and action-space pairing;
- success, event-order, physical-sanity, early-close, and reopen aggregates; and
- the published AUC and crossed-factor interval.

The verifier then rebuilds the analysis JSON, integrity report, Markdown table, CSV table,
and six SVG figures. It uses the existing registered analysis functions.

### Smoke path

`make smoke` selects one six-demonstration ladder and one model seed. It trains both action
spaces for two epochs and runs three development trials per policy. The runner marks every
record as `non_efficacy_smoke=true`. The complete EFF-001 finalizer rejects smoke records.

The smoke limit changed from one to three trials per policy. This change affects only the
non-efficacy smoke mode. It does not change the frozen primary run, protocol, result, or
locked data.

### Media

`scripts/render_bc_rollout.py` now accepts `--eval-mode efficiency`. This allows exact
EFF-001 development trial IDs to be rendered. It does not change policy execution.

The published comparison uses cell key `b30_L2_seed0` and trial 9001. The action-space
pair shares the same demonstrations and trial definition. The joint policy succeeds. The
EE policy has an event-order failure. The EE video is accelerated only during GIF assembly.

### Archive and release metadata

`scripts/package_raw_evidence.py` inventories and hashes the frozen raw directory. It also
creates the upload tarball. The archive contains no locked evaluation or protocol-v2 final
holdout data.

The release adds:

- an MIT license for original code;
- a CC BY 4.0 notice for evidence;
- Apache 2.0 attribution for the existing third-party robot model;
- `CITATION.cff`;
- version 1.0.0 package metadata; and
- a headless GitHub Actions workflow.

## Evidence And Verification

### Compact result verification

```bash
make verify-result
```

- Result: passed.
- Output artifact: `outputs/public_result_verification/`.
- What this proves: the tracked compact bundle has 150 registered cells and 3,600
  internally consistent development outcomes; the registered analysis reproduces the
  published AUC and interval.
- What this does not prove: it does not retrain policies or reproduce simulator dynamics
  from model weights.

### Closed-loop smoke test

```bash
make smoke
```

- Result: passed in about 21 seconds after dependencies were present.
- Output artifact: `outputs/reproduction_smoke/`.
- What this proves: demo generation, two-epoch training, model loading, both action
  adapters, MuJoCo execution, and trial logging work together.
- What this does not prove: the two-epoch policies are not efficacy evidence. All six
  trials failed event-order gates, which is acceptable for this plumbing test.

### Complete tests

```bash
PYTHONPATH=src .venv/bin/python -m pytest
```

- Result: **207 passed in 104.48 seconds** on macOS with graphics access.
- Output artifact: terminal test record in this task.
- What this proves: the complete local unit, contract, integrity, controller, task, smoke,
  and vision test suite passed after the release change.
- What this does not prove: GitHub-hosted Linux CI has not run until the branch is pushed.

### Raw archive

```bash
PYTHONPATH=src .venv/bin/python scripts/package_raw_evidence.py
shasum -a 256 /private/tmp/so101-action-space-benchmark-eff001-raw-v1.tar.gz
tar -tzf /private/tmp/so101-action-space-benchmark-eff001-raw-v1.tar.gz
```

- Result: passed.
- Output artifact:
  `/private/tmp/so101-action-space-benchmark-eff001-raw-v1.tar.gz`.
- Compressed bytes: 947,248,021.
- Uncompressed bytes: 1,303,962,817.
- File count: 946.
- SHA-256:
  `24e6b1e7e28ba6bfa97d8bed11668d3730bc9655a1bdc04607e1c8a587f735f1`.
- Zenodo record: [10.5281/zenodo.21854125](https://doi.org/10.5281/zenodo.21854125).
- Zenodo upload MD5: `ba9d90e8481f501dcb77bf73a5a861ab`.
- What this proves: the raw artifact set is public, durable, versioned, and hash-indexed.
- What this does not prove: publication does not re-execute training or simulation.

### Syntax and link checks

```bash
ruby -e 'require "yaml"; YAML.parse_file(".github/workflows/ci.yml"); YAML.parse_file("CITATION.cff")'
git diff --check
```

- Result: passed.
- README relative-link check: passed.
- Media format check: passed for SVG, GIF, and all MP4 files.

## Demo Videos / Visual Artifacts

- Open the comparison GIF:
  [`eff001-policy-comparison.gif`](</Users/matthewwoodcock/Developer/Simplified VLA Structure/docs/assets/eff001-policy-comparison.gif>).
- Open the full joint rollout:
  [`eff001-joint-success.mp4`](</Users/matthewwoodcock/Developer/Simplified VLA Structure/docs/assets/eff001-joint-success.mp4>).
- Open the full EE rollout:
  [`eff001-ee-failure.mp4`](</Users/matthewwoodcock/Developer/Simplified VLA Structure/docs/assets/eff001-ee-failure.mp4>).
- Open the success curve:
  [`eff001-success-curve.svg`](</Users/matthewwoodcock/Developer/Simplified VLA Structure/docs/assets/eff001-success-curve.svg>).

The media files are committed. The source policy weights remain in ignored raw outputs.
Regenerate the exact policy MP4 files with:

```bash
PYTHONPATH=src .venv/bin/python scripts/render_bc_rollout.py \
  --policy outputs/state_bc_efficiency_curve_primary/primary-curve/cells/b30_L2_seed0_joint_delta/joint_delta_hybrid_nn_gripper_mlp_seed_0.json \
  --trial-id 9001 --eval-mode efficiency --search-window 24 \
  --output outputs/eff001_joint_trial9001.mp4

PYTHONPATH=src .venv/bin/python scripts/render_bc_rollout.py \
  --policy outputs/state_bc_efficiency_curve_primary/primary-curve/cells/b30_L2_seed0_ee_tool_delta/ee_tool_delta_hybrid_nn_gripper_mlp_seed_0.json \
  --trial-id 9001 --eval-mode efficiency --search-window 24 \
  --output outputs/eff001_ee_trial9001.mp4
```

## Decisions Made

- Decision: use **SO-101 Action-Space Benchmark** as the public name.
  Reason: it states the robot and the research question without claiming that a VLA exists.
- Decision: keep the existing GitHub URL and `svla` import package.
  Reason: a cosmetic rename should not break links, imports, or old experiment records.
- Decision: commit compact rollout outcomes, not model weights.
  Reason: the compact record supports fast independent analysis. The raw archive preserves
  model and demonstration artifacts.
- Decision: show one matched EFF-001 success/failure pair.
  Reason: matched trial identity is more honest than unrelated showcase clips.
- Decision: do not rerun EFF-001 or open any locked split.
  Reason: this is a publication change, not a new experiment.

## Risks And Limitations

- Risk or limitation: the Zenodo record stores one compressed archive.
  Why it matters: users must download the archive to inspect individual raw files.
- Risk or limitation: the GIF compares one matched trial.
  Why it matters: it illustrates a real outcome, but the 3,600-rollout aggregate is the
  scientific evidence.
- Risk or limitation: compact evidence omits policy weights and full telemetry.
  Why it matters: `make verify-result` reproduces the analysis, not training or physics.
- Risk or limitation: the Zenodo DOI identifies the raw evidence dataset, not the software.
  Why it matters: cite `CITATION.cff` for the software and the DOI for the raw evidence.

## Action Items

- [x] Merge the focused release branch through PR #1.
- [x] Confirm the headless GitHub Actions run.
- [ ] Update the repository description and topics.
- [x] Upload the raw archive to Zenodo and add the durable URL and DOI to
  `evidence/raw/manifest.json`.
- [ ] Create the `v1.0.0` tag and GitHub release.
- [ ] Review the final public GitHub page at normal laptop width.

## Files Changed

- `README.md` - recruiter-first abstract, media, result, reproduction, and evidence index.
- `CHANGELOG.md` - public 1.0.0 release notes.
- `RESULTS.md` - compact and raw evidence pointers.
- `pyproject.toml` - accurate distribution name, description, and 1.0.0 version.
- `Makefile` - one-command setup, result verification, smoke, and tests.
- `.github/workflows/ci.yml` - headless result and test CI.
- `LICENSE` - MIT license for original code.
- `NOTICE` - third-party and evidence attribution.
- `CITATION.cff` - citation metadata.
- `requirements-verify.txt` - minimal verifier dependency.
- `docs/assets/*` - result curve, comparison GIF, and exact rollout MP4 files.
- `evidence/LICENSE.md` - CC BY 4.0 evidence terms.
- `evidence/public/*` - compact rollout records, hash manifest, and guide.
- `evidence/raw/manifest.json` - complete raw artifact inventory and archive hash.
- `evidence/README.md` - public evidence workflow.
- `scripts/build_public_evidence.py` - deterministic compact bundle builder.
- `scripts/verify_public_result.py` - fail-closed public result verifier.
- `scripts/package_raw_evidence.py` - raw inventory and archive packager.
- `scripts/render_bc_rollout.py` - EFF-001 development render mode.
- `scripts/run_state_bc_efficiency_curve.py` - three-trial smoke limit.
- `tests/test_public_result_verification.py` - exact-result and tamper-rejection tests.

## Current Verdict

**Ready for the final GitHub v1.0.0 publication.**

The code, compact evidence, media, documentation, Linux CI, and durable raw archive are
ready. The research result and locked-split boundaries did not change. The remaining
release actions are the GitHub tag, release entry, repository metadata, and landing-page
review.
