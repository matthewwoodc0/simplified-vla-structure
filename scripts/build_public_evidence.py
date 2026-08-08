#!/usr/bin/env python3
"""Build the compact, tracked EFF-001 evidence bundle from frozen raw outputs.

This command packages existing records. It does not train or run a policy.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.efficiency_finalizer import sha256_file


DEFAULT_RUN_SUMMARY = (
    PROJECT_ROOT
    / "outputs"
    / "state_bc_efficiency_curve_primary"
    / "primary-curve"
    / "efficiency_run_summary.json"
)
DEFAULT_ANALYSIS = DEFAULT_RUN_SUMMARY.parent / "analysis" / "efficiency_analysis.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "evidence" / "public" / "eff-001-records.json.gz"
DEFAULT_MANIFEST = PROJECT_ROOT / "evidence" / "public" / "manifest.json"

CELL_FIELDS = (
    "format", "status", "cell_id", "budget", "ladder_id", "model_seed",
    "action_space", "demo_trial_ids", "demo_identity_hash",
    "demo_source_path_sha256", "evaluation_trial_ids",
    "evaluation_identity_hash", "protocol_sha256", "recipe_hash",
    "execution_source_identity", "execution_mode", "eval_split",
    "non_efficacy_smoke", "epochs_executed", "eval_limit",
    "registered_eval_total", "evaluated_spec_count", "n_trials",
    "success_count", "success_rate", "event_order_valid_rate",
    "physical_sanity_pass_rate", "early_close_trials", "reopen_events",
    "joint_limit_clipped_step_rate", "infeasible_step_rate",
    "supervised_timestep_count", "training_wall_time_s", "rollout_wall_time_s",
    "model_bytes", "peak_process_memory_bytes", "peak_process_memory_delta_bytes",
    "model_sha256", "trials_sha256",
)

TRIAL_FIELDS = (
    "cell_id", "trial_id", "seed", "budget", "ladder_id", "action_space",
    "success", "failure_category", "event_order_valid", "physical_sanity_pass",
    "early_close", "reopen_events", "non_efficacy_smoke", "evaluation_protocol",
)


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"


def _resolve_artifact(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _model_artifact_bytes(model_path: Path) -> int:
    total = model_path.stat().st_size
    descriptor = json.loads(model_path.read_text(encoding="utf-8"))
    for field in ("mlp_path", "nn_path"):
        component = descriptor.get(field)
        if component is None:
            continue
        component_path = Path(str(component))
        if not component_path.is_absolute():
            component_path = model_path.parent / component_path
        total += component_path.stat().st_size
    return total


def build_bundle(run_summary_path: Path, analysis_path: Path) -> dict[str, Any]:
    run_summary_path = run_summary_path.resolve()
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8"))
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    run_manifest_path = run_summary_path.with_name(f"{run_summary_path.stem}.manifest.json")
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))

    cells: list[dict[str, Any]] = []
    trials_by_cell: dict[str, list[dict[str, Any]]] = {}
    for source in sorted(run_summary["cells"], key=lambda row: row["cell_id"]):
        cell = {field: source.get(field) for field in CELL_FIELDS}
        cell["model_artifact_bytes"] = _model_artifact_bytes(
            _resolve_artifact(str(source["model_path"]))
        )
        rows = []
        with _resolve_artifact(str(source["trials_path"])).open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                source_trial = json.loads(line)
                trial = {field: source_trial.get(field) for field in TRIAL_FIELDS}
                protocol = trial.get("evaluation_protocol") or {}
                trial["evaluation_protocol"] = {
                    field: protocol.get(field)
                    for field in (
                        "format", "version", "config_sha256", "eval_split", "mode",
                        "non_efficacy_smoke", "not_protocol_v2_alias",
                    )
                }
                rows.append(trial)
        cells.append(cell)
        trials_by_cell[str(cell["cell_id"])] = rows

    return {
        "format": "so101_eff_001_public_evidence_v1",
        "study_id": "EFF-001",
        "status": "complete",
        "source": {
            "run_summary_sha256": sha256_file(run_summary_path),
            "run_manifest_sha256": sha256_file(run_manifest_path),
            "execution_git_commit": run_manifest["git_commit_sha"],
            "execution_source_identity": run_manifest["metadata"]["execution_source_identity"],
            "protocol_sha256": run_summary["protocol_sha256"],
            "recipe_hash": run_summary["recipe_hash"],
            "development_evaluation_identity": cells[0]["evaluation_identity_hash"],
        },
        "scope": {
            "eval_split": "development", "non_efficacy_smoke": False,
            "locked_evaluation_accessed": False, "protocol_v2_final_accessed": False,
            "phase6b_started": False,
        },
        "expected": {
            "budgets": [6, 12, 18, 24, 30], "ladders": ["L0", "L1", "L2"],
            "model_seeds": [0, 1, 2, 3, 4],
            "action_spaces": ["joint_delta", "ee_tool_delta"],
            "cell_count": 150, "trials_per_cell": 24, "rollout_count": 3600,
            "epochs": 300, "bootstrap_replicates": 10000, "confidence_level": 0.95,
        },
        "published_primary_result": analysis["primary_result"],
        "cells": cells,
        "trials_by_cell": trials_by_cell,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build compact public evidence from the frozen EFF-001 raw run."
    )
    parser.add_argument("--run-summary", type=Path, default=DEFAULT_RUN_SUMMARY)
    parser.add_argument("--analysis", type=Path, default=DEFAULT_ANALYSIS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)

    payload = build_bundle(args.run_summary, args.analysis)
    raw = _json_bytes(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0) as zipped:
            zipped.write(raw)
    digest = sha256_file(args.output)
    manifest = {
        "format": "so101_eff_001_public_evidence_manifest_v1", "study_id": "EFF-001",
        "artifact": args.output.name, "bytes": args.output.stat().st_size,
        "sha256": digest, "uncompressed_bytes": len(raw), "cell_count": 150,
        "rollout_count": 3600, "license": "CC-BY-4.0",
        "source_run_summary_sha256": payload["source"]["run_summary_sha256"],
        "source_run_manifest_sha256": payload["source"]["run_manifest_sha256"],
    }
    args.manifest.write_bytes(_json_bytes(manifest))
    print(f"wrote {args.output} ({args.output.stat().st_size} bytes, sha256={digest})")
    print(f"wrote {args.manifest}")


if __name__ == "__main__":
    main()
