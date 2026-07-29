"""Integrity and determinism tests for the EFF-001 finalizer."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from analysis.efficiency_finalizer import (
    IntegrityError,
    finalize_primary_run,
    sha256_file,
    validate_primary_run,
)
from svla.efficiency.protocol import (
    EFFICIENCY_PROTOCOL_PATH,
    build_fit_matrix,
    load_efficiency_protocol,
    sha256_json,
)


ROOT = Path(__file__).resolve().parents[1]
REGISTRATION_PATH = (
    ROOT / "evidence" / "state_bc_efficiency_curve_registration.json"
)


class SyntheticRun:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.run_dir = root / "primary-curve"
        self.run_dir.mkdir(parents=True)
        self.summary_path = self.run_dir / "efficiency_run_summary.json"
        self.manifest_path = self.run_dir / "efficiency_run_summary.manifest.json"
        self.protocol = load_efficiency_protocol()
        self.eval_trial_ids = [
            spec.trial_id for spec in self.protocol.split_specs("development")
        ]
        self.evaluation_identity = sha256_json(
            {
                "eval_split": "development",
                "trial_ids": self.eval_trial_ids,
            }
        )
        self.execution_source_hashes = {
            "scripts/run_state_bc_efficiency_curve.py": "a" * 64,
            "src/svla/state_bc.py": "b" * 64,
        }
        self.execution_source_identity = sha256_json(
            self.execution_source_hashes
        )
        self.demo_dir = root / "demo_pool"
        self.demo_dir.mkdir(parents=True)
        self.demo_path_by_id = {}
        for demo in self.protocol.data["demo_pool"]["demos"]:
            trial_id = int(demo["trial_id"])
            path = self.demo_dir / f"demo_{trial_id}.json"
            path.write_text(
                json.dumps({"trial_id": trial_id}, sort_keys=True),
                encoding="utf-8",
            )
            self.demo_path_by_id[trial_id] = path
        self.summary = self._build_summary()
        self.write()

    def _build_summary(self) -> dict:
        cells = []
        for index, expected in enumerate(build_fit_matrix(self.protocol)):
            cell_dir = self.run_dir / "cells" / expected.cell_id
            cell_dir.mkdir(parents=True)
            model_path = cell_dir / "model.json"
            trials_path = cell_dir / "policy_trials.jsonl"
            model_path.write_text(
                json.dumps({"cell_id": expected.cell_id}, sort_keys=True),
                encoding="utf-8",
            )
            trial_rows = []
            for trial_index, trial_id in enumerate(self.eval_trial_ids):
                success = (trial_index + index) % 4 != 0
                trial_rows.append(
                    {
                        "cell_id": expected.cell_id,
                        "trial_id": trial_id,
                        "non_efficacy_smoke": False,
                        "evaluation_protocol": {
                            "eval_split": "development",
                            "mode": "primary-curve",
                        },
                        "success": success,
                        "failure_category": (
                            "success" if success else "event_order_failure"
                        ),
                    }
                )
            trials_path.write_text(
                "".join(
                    json.dumps(row, sort_keys=True) + "\n" for row in trial_rows
                ),
                encoding="utf-8",
            )
            success_count = sum(bool(row["success"]) for row in trial_rows)
            demo_paths = [
                self.demo_path_by_id[trial_id]
                for trial_id in expected.demo_trial_ids
            ]
            demo_hashes = [sha256_file(path) for path in demo_paths]
            cells.append(
                {
                    "format": "svla_state_bc_efficiency_cell_v1",
                    "status": "completed",
                    **expected.to_dict(),
                    "non_efficacy_smoke": False,
                    "execution_mode": "primary-curve",
                    "eval_split": "development",
                    "epochs_executed": 300,
                    "eval_limit": None,
                    "registered_eval_total": 24,
                    "evaluated_spec_count": 24,
                    "evaluation_trial_ids": list(self.eval_trial_ids),
                    "evaluation_identity_hash": self.evaluation_identity,
                    "success_count": success_count,
                    "success_rate": success_count / 24,
                    "n_trials": 24,
                    "event_order_valid_rate": success_count / 24,
                    "physical_sanity_pass_rate": (success_count + 1) / 25,
                    "early_close_trials": index % 3,
                    "reopen_events": index % 5,
                    "joint_limit_clipped_step_rate": 0.01 * (index % 3),
                    "infeasible_step_rate": 0.005 * (index % 2),
                    "supervised_timestep_count": expected.budget * 100,
                    "training_wall_time_s": 1.0 + index / 100,
                    "rollout_wall_time_s": 2.0 + index / 100,
                    "model_bytes": model_path.stat().st_size,
                    "peak_process_memory_bytes": 1_000_000 + index,
                    "peak_process_memory_delta_bytes": index,
                    "demo_source_paths": [str(path) for path in demo_paths],
                    "demo_source_path_sha256": demo_hashes,
                    "execution_source_identity": self.execution_source_identity,
                    "model_path": str(model_path),
                    "model_sha256": sha256_file(model_path),
                    "trials_path": str(trials_path),
                    "trials_sha256": sha256_file(trials_path),
                    "protocol_metadata": {
                        "eval_split": "development",
                        "mode": "primary-curve",
                        "non_efficacy_smoke": False,
                        "config_sha256": self.protocol.sha256,
                    },
                }
            )
        return {
            "format": "svla_state_bc_efficiency_run_summary_v1",
            "mode": "primary-curve",
            "non_efficacy_smoke": False,
            "protocol_path": str(self.protocol.path),
            "protocol_sha256": self.protocol.sha256,
            "recipe_hash": self.protocol.recipe_hash,
            "eval_split": "development",
            "allow_locked_evaluation": False,
            "primary_curve_executed": True,
            "locked_evaluation_accessed": False,
            "epochs_executed": 300,
            "eval_limit": None,
            "selected_cell_count": 150,
            "planned_full_matrix_cell_count": 150,
            "cells": cells,
        }

    def write(self) -> None:
        self.summary_path.write_text(
            json.dumps(self.summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        manifest = {
            "format": "svla_experiment_manifest_v1",
            "git_commit_sha": "c" * 40,
            "git_dirty": False,
            "git_has_staged_changes": False,
            "git_has_unstaged_changes": False,
            "git_has_untracked_files": False,
            "metadata": {
                "mode": "primary-curve",
                "non_efficacy_smoke": False,
                "allow_locked_evaluation": False,
                "recipe_hash": self.protocol.recipe_hash,
                "execution_source_identity": self.execution_source_identity,
                "execution_source_hashes": self.execution_source_hashes,
            },
            "output_files": [
                {
                    "path": str(self.summary_path),
                    "sha256": sha256_file(self.summary_path),
                }
            ],
        }
        self.manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def validate(self) -> None:
        validate_primary_run(
            run_summary_path=self.summary_path,
            protocol_path=EFFICIENCY_PROTOCOL_PATH,
            registration_path=REGISTRATION_PATH,
        )


@pytest.fixture
def synthetic_run(tmp_path: Path) -> SyntheticRun:
    return SyntheticRun(tmp_path / "run")


def test_valid_synthetic_150_cell_matrix_finalizes(
    synthetic_run: SyntheticRun, tmp_path: Path
):
    synthetic_run.validate()
    analysis = finalize_primary_run(
        run_summary_path=synthetic_run.summary_path,
        protocol_path=EFFICIENCY_PROTOCOL_PATH,
        registration_path=REGISTRATION_PATH,
        output_dir=tmp_path / "analysis",
    )
    assert analysis["integrity"]["cell_count"] == 150
    assert analysis["integrity"]["rollout_count"] == 3600
    assert len(analysis["primary_result"]["paired_unit_auc_values"]) == 15
    assert all(
        row["model_artifact_bytes"] >= row["model_bytes"]
        for row in analysis["costs"]["by_action_space"]
    )
    assert {
        row["failure_category"] for row in analysis["failure_categories"]
    } == {"event_order_failure", "success"}
    assert (tmp_path / "analysis" / "efficiency_analysis.json").is_file()
    assert (tmp_path / "analysis" / "artifact_index.json").is_file()
    assert len(list((tmp_path / "analysis").glob("*.svg"))) == 6


def test_missing_cell_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"].pop()
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="150 cells|missing registered cells"):
        synthetic_run.validate()


def test_duplicate_cell_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][-1] = copy.deepcopy(
        synthetic_run.summary["cells"][0]
    )
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="duplicate cell IDs"):
        synthetic_run.validate()


def test_incorrect_budget_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][0]["budget"] = 7
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="incorrect budget|budget set"):
        synthetic_run.validate()


def test_wrong_split_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][0]["eval_split"] = "locked_evaluation"
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="eval_split is not development"):
        synthetic_run.validate()


def test_smoke_contamination_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][0]["non_efficacy_smoke"] = True
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="smoke"):
        synthetic_run.validate()


def test_epoch_mismatch_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][0]["epochs_executed"] = 2
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="epochs_executed"):
        synthetic_run.validate()


def test_trial_count_mismatch_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][0]["n_trials"] = 23
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="n_trials is not 24|3,600"):
        synthetic_run.validate()


def test_demo_parity_mismatch_rejected(synthetic_run: SyntheticRun):
    first = synthetic_run.summary["cells"][0]
    second = next(
        row
        for row in synthetic_run.summary["cells"]
        if row["budget"] == first["budget"]
        and row["ladder_id"] == first["ladder_id"]
        and row["model_seed"] == first["model_seed"]
        and row["action_space"] != first["action_space"]
    )
    second["demo_source_path_sha256"] = list(
        second["demo_source_path_sha256"]
    )
    second["demo_source_path_sha256"][0] = "d" * 64
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="mismatched demo_source_path_sha256"):
        synthetic_run.validate()


def test_source_identity_mismatch_rejected(synthetic_run: SyntheticRun):
    synthetic_run.summary["cells"][0]["execution_source_identity"] = "e" * 64
    synthetic_run.write()
    with pytest.raises(IntegrityError, match="execution_source_identity"):
        synthetic_run.validate()


@pytest.mark.parametrize("artifact", ["model", "trial"])
def test_model_or_trial_hash_mismatch_rejected(
    synthetic_run: SyntheticRun, artifact: str
):
    cell = synthetic_run.summary["cells"][0]
    path = Path(cell["model_path" if artifact == "model" else "trials_path"])
    path.write_bytes(path.read_bytes() + b"tamper")
    with pytest.raises(IntegrityError, match=f"{artifact} SHA-256 mismatch"):
        synthetic_run.validate()


def test_output_is_deterministic(synthetic_run: SyntheticRun, tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    for output_dir in (first, second):
        finalize_primary_run(
            run_summary_path=synthetic_run.summary_path,
            protocol_path=EFFICIENCY_PROTOCOL_PATH,
            registration_path=REGISTRATION_PATH,
            output_dir=output_dir,
        )
    first_files = {
        path.name: path.read_bytes() for path in sorted(first.iterdir())
    }
    second_files = {
        path.name: path.read_bytes() for path in sorted(second.iterdir())
    }
    assert first_files == second_files


def test_failed_gate_writes_only_integrity_report(
    synthetic_run: SyntheticRun, tmp_path: Path
):
    synthetic_run.summary["cells"].pop()
    synthetic_run.write()
    output_dir = tmp_path / "failed"
    with pytest.raises(IntegrityError):
        finalize_primary_run(
            run_summary_path=synthetic_run.summary_path,
            protocol_path=EFFICIENCY_PROTOCOL_PATH,
            registration_path=REGISTRATION_PATH,
            output_dir=output_dir,
        )
    assert [path.name for path in output_dir.iterdir()] == [
        "efficiency_integrity_report.json"
    ]
    report = json.loads(
        (output_dir / "efficiency_integrity_report.json").read_text()
    )
    assert report["passed"] is False
    assert report["scientific_results_written"] is False
