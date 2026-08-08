#!/usr/bin/env python3
"""Verify and reproduce EFF-001 from the compact public evidence bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from analysis.efficiency_finalizer import (
    _csv_text,
    _figure_payloads,
    _markdown_results,
    build_analysis,
)
from svla.efficiency.protocol import build_fit_matrix, load_efficiency_protocol


DEFAULT_EVIDENCE = PROJECT_ROOT / "evidence" / "public" / "eff-001-records.json.gz"
DEFAULT_MANIFEST = PROJECT_ROOT / "evidence" / "public" / "manifest.json"
DEFAULT_RESULT = PROJECT_ROOT / "evidence" / "state_bc_efficiency_curve_results.json"
DEFAULT_REGISTRATION = PROJECT_ROOT / "evidence" / "state_bc_efficiency_curve_registration.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs" / "public_result_verification"
TOLERANCE = 1e-12


class PublicEvidenceError(ValueError):
    """The compact evidence failed a reproducibility or integrity gate."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"


def _close(actual: float, expected: float, label: str) -> None:
    if abs(float(actual) - float(expected)) > TOLERANCE:
        raise PublicEvidenceError(f"{label} mismatch: computed {actual!r}, expected {expected!r}")


def _mean_bool(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    return sum(bool(row.get(field)) for row in rows) / len(rows)


def load_and_validate(
    *,
    evidence_path: Path,
    manifest_path: Path,
    result_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != "so101_eff_001_public_evidence_manifest_v1":
        raise PublicEvidenceError("public evidence manifest format is incorrect")
    if evidence_path.stat().st_size != int(manifest.get("bytes", -1)):
        raise PublicEvidenceError("public evidence byte count does not match manifest")
    if _sha256_file(evidence_path) != manifest.get("sha256"):
        raise PublicEvidenceError("public evidence SHA-256 does not match manifest")
    with gzip.open(evidence_path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("format") != "so101_eff_001_public_evidence_v1":
        raise PublicEvidenceError("public evidence format is incorrect")
    if payload.get("study_id") != "EFF-001" or payload.get("status") != "complete":
        raise PublicEvidenceError("public evidence is not a completed EFF-001 record")

    expected_scope = {
        "eval_split": "development", "non_efficacy_smoke": False,
        "locked_evaluation_accessed": False, "protocol_v2_final_accessed": False,
        "phase6b_started": False,
    }
    if payload.get("scope") != expected_scope:
        raise PublicEvidenceError("public evidence scope or access flags are incorrect")

    protocol = load_efficiency_protocol()
    registration = json.loads(DEFAULT_REGISTRATION.read_text(encoding="utf-8"))
    source = payload.get("source", {})
    if source.get("protocol_sha256") != protocol.sha256:
        raise PublicEvidenceError("public evidence protocol SHA-256 is incorrect")
    if source.get("recipe_hash") != protocol.recipe_hash:
        raise PublicEvidenceError("public evidence recipe hash is incorrect")
    if registration.get("protocol", {}).get("sha256") != protocol.sha256:
        raise PublicEvidenceError("tracked registration does not match the protocol")
    if registration.get("recipe_hash") != protocol.recipe_hash:
        raise PublicEvidenceError("tracked registration recipe hash is incorrect")

    required_expected = {
        "budgets": [6, 12, 18, 24, 30], "ladders": ["L0", "L1", "L2"],
        "model_seeds": [0, 1, 2, 3, 4],
        "action_spaces": ["joint_delta", "ee_tool_delta"],
        "cell_count": 150, "trials_per_cell": 24, "rollout_count": 3600,
        "epochs": 300, "bootstrap_replicates": 10000, "confidence_level": 0.95,
    }
    if payload.get("expected") != required_expected:
        raise PublicEvidenceError("public evidence expected-matrix contract is incorrect")

    cells = payload.get("cells")
    trials_by_cell = payload.get("trials_by_cell")
    if not isinstance(cells, list) or len(cells) != 150:
        raise PublicEvidenceError("public evidence must contain exactly 150 cells")
    if not isinstance(trials_by_cell, dict) or len(trials_by_cell) != 150:
        raise PublicEvidenceError("public evidence must contain trials for 150 cells")

    expected_cells = {cell.cell_id: cell.to_dict() for cell in build_fit_matrix(protocol)}
    seen: set[str] = set()
    total_rollouts = 0
    for cell in cells:
        cell_id = str(cell.get("cell_id"))
        if cell_id in seen:
            raise PublicEvidenceError(f"duplicate cell: {cell_id}")
        seen.add(cell_id)
        registered = expected_cells.get(cell_id)
        if registered is None:
            raise PublicEvidenceError(f"unregistered cell: {cell_id}")
        for field in (
            "budget",
            "ladder_id",
            "model_seed",
            "action_space",
            "demo_trial_ids",
            "demo_identity_hash",
            "recipe_hash",
            "protocol_sha256",
        ):
            if cell.get(field) != registered.get(field):
                raise PublicEvidenceError(f"cell {cell_id} has incorrect {field}")
        fixed_contract = {
            "format": "svla_state_bc_efficiency_cell_v1", "status": "completed",
            "execution_mode": "primary-curve", "eval_split": "development",
            "non_efficacy_smoke": False, "epochs_executed": 300, "eval_limit": None,
            "registered_eval_total": 24, "evaluated_spec_count": 24, "n_trials": 24,
        }
        for field, value in fixed_contract.items():
            if cell.get(field) != value:
                raise PublicEvidenceError(f"cell {cell_id} has incorrect {field}")
        rows = trials_by_cell.get(cell_id)
        if not isinstance(rows, list) or len(rows) != 24:
            raise PublicEvidenceError(f"cell {cell_id} must have exactly 24 trials")
        if [row.get("trial_id") for row in rows] != cell.get("evaluation_trial_ids"):
            raise PublicEvidenceError(f"cell {cell_id} trial IDs are not aligned")
        for row in rows:
            if (
                row.get("cell_id") != cell_id
                or row.get("action_space") != cell.get("action_space")
                or row.get("seed") != cell.get("model_seed")
            ):
                raise PublicEvidenceError(f"cell {cell_id} trial identity mismatch")
            if row.get("non_efficacy_smoke") is not False:
                raise PublicEvidenceError(f"cell {cell_id} contains smoke evidence")
            trial_protocol = row.get("evaluation_protocol", {})
            if (
                trial_protocol.get("eval_split") != "development"
                or trial_protocol.get("mode") != "primary-curve"
                or trial_protocol.get("non_efficacy_smoke") is not False
                or trial_protocol.get("config_sha256") != protocol.sha256
            ):
                raise PublicEvidenceError(f"cell {cell_id} trial protocol mismatch")
        success_count = sum(bool(row.get("success")) for row in rows)
        if success_count != int(cell.get("success_count", -1)):
            raise PublicEvidenceError(f"cell {cell_id} success count is inconsistent")
        _close(cell["success_rate"], success_count / 24, f"{cell_id} success rate")
        _close(
            cell["event_order_valid_rate"],
            _mean_bool(rows, "event_order_valid"),
            f"{cell_id} event-order rate",
        )
        _close(
            cell["physical_sanity_pass_rate"],
            _mean_bool(rows, "physical_sanity_pass"),
            f"{cell_id} physical-sanity rate",
        )
        if int(cell["early_close_trials"]) != sum(bool(row.get("early_close")) for row in rows):
            raise PublicEvidenceError(f"cell {cell_id} early-close count is inconsistent")
        if int(cell["reopen_events"]) != sum(int(row.get("reopen_events") or 0) for row in rows):
            raise PublicEvidenceError(f"cell {cell_id} reopen count is inconsistent")
        total_rollouts += len(rows)
    if seen != set(expected_cells):
        raise PublicEvidenceError("public evidence does not contain the registered matrix")
    if total_rollouts != 3600:
        raise PublicEvidenceError("public evidence must contain exactly 3,600 rollouts")

    pair_groups: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    for cell in cells:
        key = (int(cell["budget"]), str(cell["ladder_id"]), int(cell["model_seed"]))
        pair_groups.setdefault(key, []).append(cell)
    if len(pair_groups) != 75:
        raise PublicEvidenceError("public evidence must contain 75 paired cell keys")
    for key, pair in pair_groups.items():
        if {row["action_space"] for row in pair} != {"joint_delta", "ee_tool_delta"}:
            raise PublicEvidenceError(f"paired cell key {key} is incomplete")
        left, right = pair
        for field in (
            "demo_trial_ids",
            "demo_identity_hash",
            "demo_source_path_sha256",
            "evaluation_trial_ids",
            "evaluation_identity_hash",
        ):
            if left.get(field) != right.get(field):
                raise PublicEvidenceError(f"paired cell key {key} mismatches {field}")

    context = {
        "protocol": protocol,
        "model_artifact_bytes_by_cell": {
            str(cell["cell_id"]): int(cell["model_artifact_bytes"])
            for cell in cells
        },
        "run_summary_sha256": source["run_summary_sha256"],
        "manifest_path": manifest_path.resolve(), "manifest_sha256": _sha256_file(manifest_path),
        "execution_git_commit": source["execution_git_commit"],
        "execution_source_identity": source["execution_source_identity"],
        "development_identity": source["development_evaluation_identity"],
    }
    analysis = build_analysis(
        cells=cells,
        trial_rows_by_cell=trials_by_cell,
        context=context,
        run_summary_path=evidence_path,
    )
    expected_result = json.loads(result_path.read_text(encoding="utf-8"))["primary_result"]
    actual = analysis["primary_result"]
    for field, value in {
        "mean_joint_normalized_auc": expected_result["mean_joint_normalized_auc"],
        "mean_ee_normalized_auc": expected_result["mean_ee_normalized_auc"],
        "mean_joint_minus_ee_auc": expected_result["mean_joint_minus_ee_auc"],
    }.items():
        _close(actual[field], value, field)
    expected_ci = expected_result["confidence_interval_95"]
    actual_ci = actual["crossed_factor_paired_ci"]
    _close(actual_ci["ci_low"], expected_ci[0], "crossed-factor CI low")
    _close(actual_ci["ci_high"], expected_ci[1], "crossed-factor CI high")
    if not all(row["joint_minus_ee_auc"] > 0.0 for row in actual["paired_unit_auc_values"]):
        raise PublicEvidenceError("not all 15 paired AUC units favor joint-delta")
    return payload, analysis


def write_outputs(output_dir: Path, analysis: Mapping[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    integrity = {
        "format": "so101_eff_001_public_verification_v1", "study_id": "EFF-001",
        "passed": True, "cell_count": 150, "rollout_count": 3600,
        "paired_cell_key_count": 75, "paired_auc_unit_count": 15,
        "scope": "registered MuJoCo pickup development design only",
    }
    payloads = {
        "efficiency_analysis.json": _json_bytes(analysis),
        "efficiency_integrity_report.json": _json_bytes(integrity),
        "efficiency_results.md": _markdown_results(analysis).encode("utf-8"),
        "efficiency_curve.csv": _csv_text(analysis).encode("utf-8"),
        **_figure_payloads(analysis),
    }
    for name, content in payloads.items():
        (output_dir / name).write_bytes(content)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Verify EFF-001 and reproduce its tables and figures."
    )
    parser.add_argument("--evidence", type=Path, default=DEFAULT_EVIDENCE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    _, analysis = load_and_validate(
        evidence_path=args.evidence,
        manifest_path=args.manifest,
        result_path=args.result,
    )
    write_outputs(args.output_dir, analysis)
    primary = analysis["primary_result"]
    ci = primary["crossed_factor_paired_ci"]
    print("PASS: EFF-001 compact evidence is complete and internally consistent.")
    print("PASS: 150 cells, 75 paired cell keys, and 3,600 rollouts verified.")
    print(
        "RESULT: joint AUC "
        f"{primary['mean_joint_normalized_auc']:.6f}; EE AUC "
        f"{primary['mean_ee_normalized_auc']:.6f}; difference "
        f"{primary['mean_joint_minus_ee_auc']:.6f}; 95% interval "
        f"[{ci['ci_low']:.6f}, {ci['ci_high']:.6f}]."
    )
    print(f"WROTE: {args.output_dir}")


if __name__ == "__main__":
    main()
