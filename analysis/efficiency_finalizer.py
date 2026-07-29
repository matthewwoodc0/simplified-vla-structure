"""Integrity-gated finalization for the registered EFF-001 primary curve.

This module reads completed experiment artifacts. It does not train, evaluate, or
modify a completed cell.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Mapping, Sequence

from analysis.efficiency_curve import (
    aggregate_cells_to_paired_units,
    paired_bootstrap_ci,
    success_differences_by_budget,
    unit_auc_pair,
)
from svla.efficiency.protocol import (
    ACTION_SPACES,
    EXPECTED_BUDGETS,
    build_fit_matrix,
    load_efficiency_protocol,
    sha256_json,
)


ANALYSIS_FORMAT = "svla_state_bc_efficiency_analysis_v1"
INTEGRITY_FORMAT = "svla_state_bc_efficiency_integrity_v1"
ARTIFACT_INDEX_FORMAT = "svla_state_bc_efficiency_artifact_index_v1"
EXPECTED_LADDERS = ("L0", "L1", "L2")
EXPECTED_SEEDS = (0, 1, 2, 3, 4)
EXPECTED_CELL_COUNT = 150
EXPECTED_TRIALS_PER_CELL = 24
EXPECTED_ROLLOUT_COUNT = 3600
EXPECTED_EPOCHS = 300


class IntegrityError(ValueError):
    """Raised when a run cannot be analyzed as registered scientific evidence."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues = tuple(str(issue) for issue in issues)
        super().__init__("EFF-001 integrity gate failed: " + "; ".join(self.issues))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        + b"\n"
    )


def _write_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _resolve_artifact_path(raw_path: str, *, run_summary_path: Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    candidates = (
        Path.cwd() / path,
        run_summary_path.parent / path,
        run_summary_path.parents[2] / path
        if len(run_summary_path.parents) >= 3
        else run_summary_path.parent / path,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return candidates[0].resolve()


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise IntegrityError([f"missing {label}: {path}"]) from exc
    except json.JSONDecodeError as exc:
        raise IntegrityError([f"invalid JSON in {label}: {path}: {exc}"]) from exc
    if not isinstance(payload, dict):
        raise IntegrityError([f"{label} must contain one JSON object: {path}"])
    return payload


def _load_trial_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise IntegrityError(
                    [f"invalid trial JSON at {path}:{line_number}: {exc}"]
                ) from exc
            if not isinstance(row, dict):
                raise IntegrityError(
                    [f"trial row must be a JSON object at {path}:{line_number}"]
                )
            rows.append(row)
    return rows


def _single_value(
    rows: Sequence[Mapping[str, Any]],
    field: str,
    issues: list[str],
) -> Any:
    values = {json.dumps(row.get(field), sort_keys=True) for row in rows}
    if len(values) != 1:
        issues.append(f"{field} is not identical across all cells")
        return None
    return rows[0].get(field) if rows else None


def _validate_expected_cell(
    row: Mapping[str, Any],
    expected: Mapping[str, Any],
    issues: list[str],
) -> None:
    for field in (
        "cell_id",
        "budget",
        "ladder_id",
        "model_seed",
        "action_space",
        "demo_trial_ids",
        "demo_identity_hash",
        "recipe_hash",
        "protocol_sha256",
        "ladder_sha256",
        "identity_hash",
    ):
        if row.get(field) != expected.get(field):
            issues.append(
                f"cell {row.get('cell_id', '<missing>')} has incorrect {field}"
            )


def validate_primary_run(
    *,
    run_summary_path: Path,
    protocol_path: Path,
    registration_path: Path,
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    dict[str, list[dict[str, Any]]],
    dict[str, Any],
]:
    """Validate the registered primary run and return loaded artifacts.

    The returned tuple is ``(run_summary, cells, trial_rows_by_cell, context)``.
    """

    run_summary_path = run_summary_path.resolve()
    protocol_path = protocol_path.resolve()
    registration_path = registration_path.resolve()
    run_summary = _load_json(run_summary_path, "run summary")
    registration = _load_json(registration_path, "registration")
    protocol = load_efficiency_protocol(protocol_path)
    expected_cells = build_fit_matrix(protocol)
    expected_by_id = {cell.cell_id: cell.to_dict() for cell in expected_cells}
    issues: list[str] = []

    registration_protocol = registration.get("protocol", {})
    if registration.get("study_id") != "EFF-001":
        issues.append("registration study_id is not EFF-001")
    if registration_protocol.get("sha256") != protocol.sha256:
        issues.append("registered protocol SHA-256 does not match the protocol file")
    if registration.get("recipe_hash") != protocol.recipe_hash:
        issues.append("registered recipe hash does not match the protocol recipe")
    if run_summary.get("format") != "svla_state_bc_efficiency_run_summary_v1":
        issues.append("run summary format is incorrect")
    if run_summary.get("mode") != "primary-curve":
        issues.append("run summary mode is not primary-curve")
    if run_summary.get("eval_split") != "development":
        issues.append("run summary eval_split is not development")
    if run_summary.get("non_efficacy_smoke") is not False:
        issues.append("run summary is contaminated by non-efficacy smoke mode")
    if run_summary.get("allow_locked_evaluation") is not False:
        issues.append("run summary claims locked-evaluation authorization")
    if run_summary.get("primary_curve_executed") is not True:
        issues.append("run summary does not mark the primary curve as executed")
    if run_summary.get("locked_evaluation_accessed") is not False:
        issues.append("run summary claims locked_evaluation access")
    if run_summary.get("protocol_sha256") != protocol.sha256:
        issues.append("run summary protocol SHA-256 does not match registration")
    if run_summary.get("recipe_hash") != protocol.recipe_hash:
        issues.append("run summary recipe hash does not match the frozen recipe")
    if run_summary.get("epochs_executed") != EXPECTED_EPOCHS:
        issues.append("run summary epochs_executed is not 300")
    if run_summary.get("eval_limit") is not None:
        issues.append("run summary eval_limit must be null")
    if run_summary.get("selected_cell_count") != EXPECTED_CELL_COUNT:
        issues.append("run summary selected_cell_count is not 150")
    if run_summary.get("planned_full_matrix_cell_count") != EXPECTED_CELL_COUNT:
        issues.append("run summary planned matrix count is not 150")

    raw_cells = run_summary.get("cells")
    if not isinstance(raw_cells, list):
        issues.append("run summary cells field is not a list")
        raw_cells = []
    cells = [dict(row) for row in raw_cells if isinstance(row, dict)]
    if len(cells) != len(raw_cells):
        issues.append("run summary contains a non-object cell")
    if len(cells) != EXPECTED_CELL_COUNT:
        issues.append(f"expected exactly 150 cells, found {len(cells)}")

    cell_ids = [str(row.get("cell_id")) for row in cells]
    duplicate_ids = sorted(
        cell_id for cell_id, count in Counter(cell_ids).items() if count > 1
    )
    if duplicate_ids:
        issues.append(f"duplicate cell IDs: {duplicate_ids[:5]}")
    actual_ids = set(cell_ids)
    expected_ids = set(expected_by_id)
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)
        unexpected = sorted(actual_ids - expected_ids)
        if missing:
            issues.append(f"missing registered cells: {missing[:5]}")
        if unexpected:
            issues.append(f"unexpected cells: {unexpected[:5]}")

    seen_model_paths: set[Path] = set()
    seen_trial_paths: set[Path] = set()
    seen_demo_hashes: dict[Path, str] = {}
    model_component_paths: set[Path] = set()
    model_artifact_bytes_by_cell: dict[str, int] = {}
    trial_rows_by_cell: dict[str, list[dict[str, Any]]] = {}
    for row in cells:
        cell_id = str(row.get("cell_id", "<missing>"))
        expected = expected_by_id.get(cell_id)
        if expected is not None:
            _validate_expected_cell(row, expected, issues)
        if row.get("format") != "svla_state_bc_efficiency_cell_v1":
            issues.append(f"cell {cell_id} format is incorrect")
        if row.get("status") != "completed":
            issues.append(f"cell {cell_id} is not completed")
        if row.get("execution_mode") != "primary-curve":
            issues.append(f"cell {cell_id} execution_mode is not primary-curve")
        if row.get("eval_split") != "development":
            issues.append(f"cell {cell_id} eval_split is not development")
        if row.get("non_efficacy_smoke") is not False:
            issues.append(f"cell {cell_id} is marked as non-efficacy smoke")
        if row.get("eval_limit") is not None:
            issues.append(f"cell {cell_id} eval_limit must be null")
        if row.get("epochs_executed") != EXPECTED_EPOCHS:
            issues.append(f"cell {cell_id} epochs_executed is not 300")
        if row.get("registered_eval_total") != EXPECTED_TRIALS_PER_CELL:
            issues.append(f"cell {cell_id} registered_eval_total is not 24")
        if row.get("evaluated_spec_count") != EXPECTED_TRIALS_PER_CELL:
            issues.append(f"cell {cell_id} evaluated_spec_count is not 24")
        if row.get("n_trials") != EXPECTED_TRIALS_PER_CELL:
            issues.append(f"cell {cell_id} n_trials is not 24")
        trial_ids = row.get("evaluation_trial_ids")
        if not isinstance(trial_ids, list) or len(trial_ids) != EXPECTED_TRIALS_PER_CELL:
            issues.append(f"cell {cell_id} does not contain 24 evaluation trial IDs")
        protocol_metadata = row.get("protocol_metadata", {})
        if not isinstance(protocol_metadata, dict):
            issues.append(f"cell {cell_id} protocol_metadata is not an object")
        else:
            if protocol_metadata.get("eval_split") != "development":
                issues.append(f"cell {cell_id} protocol metadata is not development")
            if protocol_metadata.get("mode") != "primary-curve":
                issues.append(f"cell {cell_id} protocol metadata mode is not primary-curve")
            if protocol_metadata.get("non_efficacy_smoke") is not False:
                issues.append(f"cell {cell_id} protocol metadata is smoke")
            if protocol_metadata.get("config_sha256") != protocol.sha256:
                issues.append(f"cell {cell_id} protocol metadata hash is incorrect")

        model_path_raw = row.get("model_path")
        trials_path_raw = row.get("trials_path")
        if not isinstance(model_path_raw, str):
            issues.append(f"cell {cell_id} model_path is missing")
            continue
        if not isinstance(trials_path_raw, str):
            issues.append(f"cell {cell_id} trials_path is missing")
            continue
        model_path = _resolve_artifact_path(
            model_path_raw, run_summary_path=run_summary_path
        )
        trials_path = _resolve_artifact_path(
            trials_path_raw, run_summary_path=run_summary_path
        )
        if model_path in seen_model_paths:
            issues.append(f"model path is reused across cells: {model_path}")
        seen_model_paths.add(model_path)
        if trials_path in seen_trial_paths:
            issues.append(f"trial path is reused across cells: {trials_path}")
        seen_trial_paths.add(trials_path)
        if not model_path.is_file():
            issues.append(f"cell {cell_id} model file is missing: {model_path}")
        elif sha256_file(model_path) != row.get("model_sha256"):
            issues.append(f"cell {cell_id} model SHA-256 mismatch")
        else:
            model_artifact_bytes = model_path.stat().st_size
            try:
                model_descriptor = json.loads(model_path.read_text(encoding="utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                model_descriptor = {}
            if isinstance(model_descriptor, dict):
                for component_field in ("mlp_path", "nn_path"):
                    component_name = model_descriptor.get(component_field)
                    if component_name is None:
                        continue
                    component_path = Path(str(component_name))
                    if not component_path.is_absolute():
                        component_path = model_path.parent / component_path
                    component_path = component_path.resolve()
                    model_component_paths.add(component_path)
                    if not component_path.is_file():
                        issues.append(
                            f"cell {cell_id} model component is missing: "
                            f"{component_path}"
                        )
                    else:
                        model_artifact_bytes += component_path.stat().st_size
            model_artifact_bytes_by_cell[cell_id] = model_artifact_bytes
        if not trials_path.is_file():
            issues.append(f"cell {cell_id} trial file is missing: {trials_path}")
            continue
        if sha256_file(trials_path) != row.get("trials_sha256"):
            issues.append(f"cell {cell_id} trial SHA-256 mismatch")
        try:
            trial_rows = _load_trial_rows(trials_path)
        except IntegrityError as exc:
            issues.extend(exc.issues)
            continue
        trial_rows_by_cell[cell_id] = trial_rows
        if len(trial_rows) != EXPECTED_TRIALS_PER_CELL:
            issues.append(
                f"cell {cell_id} trial file has {len(trial_rows)} rows, expected 24"
            )
        stored_trial_ids = [int(item.get("trial_id", -1)) for item in trial_rows]
        if stored_trial_ids != trial_ids:
            issues.append(f"cell {cell_id} trial IDs do not match its manifest")
        for item in trial_rows:
            if item.get("cell_id") != cell_id:
                issues.append(f"cell {cell_id} has a trial row with another cell_id")
                break
            if item.get("non_efficacy_smoke") is not False:
                issues.append(f"cell {cell_id} has a smoke-marked trial row")
                break
            eval_meta = item.get("evaluation_protocol", {})
            if (
                not isinstance(eval_meta, dict)
                or eval_meta.get("eval_split") != "development"
                or eval_meta.get("mode") != "primary-curve"
            ):
                issues.append(
                    f"cell {cell_id} has a non-development trial protocol record"
                )
                break

        demo_paths = row.get("demo_source_paths")
        demo_hashes = row.get("demo_source_path_sha256")
        if (
            not isinstance(demo_paths, list)
            or not isinstance(demo_hashes, list)
            or len(demo_paths) != int(row.get("budget", -1))
            or len(demo_hashes) != len(demo_paths)
        ):
            issues.append(f"cell {cell_id} demo source path contract is incomplete")
        else:
            for raw_demo_path, expected_hash in zip(demo_paths, demo_hashes):
                demo_path = _resolve_artifact_path(
                    str(raw_demo_path), run_summary_path=run_summary_path
                )
                prior_hash = seen_demo_hashes.get(demo_path)
                if prior_hash is not None and prior_hash != expected_hash:
                    issues.append(
                        f"demo source has conflicting hashes across cells: {demo_path}"
                    )
                    continue
                seen_demo_hashes[demo_path] = str(expected_hash)
                if not demo_path.is_file():
                    issues.append(
                        f"cell {cell_id} demo source file is missing: {demo_path}"
                    )
                elif sha256_file(demo_path) != expected_hash:
                    issues.append(
                        f"cell {cell_id} demo source SHA-256 mismatch: {demo_path}"
                    )

    if sum(int(row.get("n_trials", 0) or 0) for row in cells) != EXPECTED_ROLLOUT_COUNT:
        issues.append("total cell rollout count is not 3,600")
    if sum(len(rows) for rows in trial_rows_by_cell.values()) != EXPECTED_ROLLOUT_COUNT:
        issues.append("total trial-file row count is not 3,600")

    budgets = sorted({int(row.get("budget", -1)) for row in cells})
    ladders = sorted({str(row.get("ladder_id")) for row in cells})
    seeds = sorted({int(row.get("model_seed", -1)) for row in cells})
    action_spaces = sorted({str(row.get("action_space")) for row in cells})
    if budgets != list(EXPECTED_BUDGETS):
        issues.append(f"budget set is incorrect: {budgets}")
    if ladders != list(EXPECTED_LADDERS):
        issues.append(f"ladder set is incorrect: {ladders}")
    if seeds != list(EXPECTED_SEEDS):
        issues.append(f"model seed set is incorrect: {seeds}")
    if action_spaces != sorted(ACTION_SPACES):
        issues.append(f"action-space set is incorrect: {action_spaces}")

    _single_value(cells, "protocol_sha256", issues)
    _single_value(cells, "recipe_hash", issues)
    execution_source_identity = _single_value(
        cells, "execution_source_identity", issues
    )
    development_identity = _single_value(cells, "evaluation_identity_hash", issues)
    evaluation_trial_ids = _single_value(cells, "evaluation_trial_ids", issues)

    paired: dict[tuple[int, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in cells:
        paired[
            (
                int(row.get("budget", -1)),
                str(row.get("ladder_id")),
                int(row.get("model_seed", -1)),
            )
        ].append(row)
    if len(paired) != 75:
        issues.append(f"expected 75 paired cell keys, found {len(paired)}")
    for key, rows in paired.items():
        if len(rows) != 2 or {row.get("action_space") for row in rows} != set(
            ACTION_SPACES
        ):
            issues.append(f"paired key {key} does not have one cell per action space")
            continue
        left, right = rows
        for field in (
            "demo_trial_ids",
            "demo_identity_hash",
            "demo_source_path_sha256",
            "evaluation_trial_ids",
            "evaluation_identity_hash",
        ):
            if left.get(field) != right.get(field):
                issues.append(f"paired key {key} has mismatched {field}")

    manifest_path = run_summary_path.with_name(
        f"{run_summary_path.stem}.manifest.json"
    )
    manifest = _load_json(manifest_path, "run-summary manifest")
    if manifest.get("format") != "svla_experiment_manifest_v1":
        issues.append("run-summary manifest format is incorrect")
    if manifest.get("git_dirty") is not False:
        issues.append("scientific execution manifest reports a dirty worktree")
    if manifest.get("git_has_staged_changes") is not False:
        issues.append("scientific execution manifest reports staged changes")
    if manifest.get("git_has_unstaged_changes") is not False:
        issues.append("scientific execution manifest reports unstaged changes")
    if manifest.get("git_has_untracked_files") is not False:
        issues.append("scientific execution manifest reports untracked files")
    metadata = manifest.get("metadata", {})
    if not isinstance(metadata, dict):
        issues.append("run-summary manifest metadata is not an object")
        metadata = {}
    if metadata.get("mode") != "primary-curve":
        issues.append("run-summary manifest mode is not primary-curve")
    if metadata.get("non_efficacy_smoke") is not False:
        issues.append("run-summary manifest is smoke-contaminated")
    if metadata.get("allow_locked_evaluation") is not False:
        issues.append("run-summary manifest claims locked-evaluation authorization")
    if metadata.get("recipe_hash") != protocol.recipe_hash:
        issues.append("run-summary manifest recipe hash is incorrect")
    if metadata.get("execution_source_identity") != execution_source_identity:
        issues.append("manifest execution-source identity differs from cell identity")
    source_hashes = metadata.get("execution_source_hashes")
    if isinstance(source_hashes, dict):
        if sha256_json(source_hashes) != execution_source_identity:
            issues.append("manifest execution-source hashes do not match their identity")
    else:
        issues.append("manifest execution-source hashes are missing")

    output_records = manifest.get("output_files", [])
    summary_records = [
        record
        for record in output_records
        if Path(str(record.get("path", ""))).name == run_summary_path.name
    ]
    if len(summary_records) != 1:
        issues.append("run-summary manifest does not contain one run-summary hash")
    elif summary_records[0].get("sha256") != sha256_file(run_summary_path):
        issues.append("run-summary manifest hash does not match the run summary")

    if issues:
        raise IntegrityError(issues)

    context = {
        "protocol": protocol,
        "registration": registration,
        "manifest": manifest,
        "manifest_path": manifest_path,
        "execution_git_commit": manifest.get("git_commit_sha"),
        "execution_source_identity": execution_source_identity,
        "development_identity": development_identity,
        "evaluation_trial_ids": evaluation_trial_ids,
        "run_summary_sha256": sha256_file(run_summary_path),
        "manifest_sha256": sha256_file(manifest_path),
        "model_component_paths": sorted(model_component_paths),
        "model_artifact_bytes_by_cell": model_artifact_bytes_by_cell,
        "demo_source_paths": sorted(seen_demo_hashes),
    }
    return run_summary, cells, trial_rows_by_cell, context


def _mean_by(
    cells: Sequence[Mapping[str, Any]],
    *,
    group_fields: Sequence[str],
    value_fields: Sequence[str],
) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[Mapping[str, Any]]] = defaultdict(list)
    for row in cells:
        grouped[tuple(row[field] for field in group_fields)].append(row)
    output: list[dict[str, Any]] = []
    for key in sorted(grouped):
        rows = grouped[key]
        record = {field: value for field, value in zip(group_fields, key)}
        record["cell_count"] = len(rows)
        for field in value_fields:
            values = [float(row[field]) for row in rows if row.get(field) is not None]
            record[field] = mean(values) if values else None
        output.append(record)
    return output


def _failure_summary(
    cells: Sequence[Mapping[str, Any]],
    trial_rows_by_cell: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    counts: dict[str, Counter[str]] = {
        action_space: Counter() for action_space in ACTION_SPACES
    }
    totals = Counter()
    for cell in cells:
        action_space = str(cell["action_space"])
        for row in trial_rows_by_cell[str(cell["cell_id"])]:
            raw_category = row.get("failure_category")
            category = (
                "success"
                if raw_category is None
                or str(raw_category).strip().lower() in {"", "none", "success"}
                else str(raw_category)
            )
            counts[action_space][category] += 1
            totals[action_space] += 1
    categories = sorted(set().union(*(counter.keys() for counter in counts.values())))
    output: list[dict[str, Any]] = []
    for category in categories:
        record: dict[str, Any] = {"failure_category": category}
        for action_space in ACTION_SPACES:
            count = int(counts[action_space][category])
            record[action_space] = {
                "count": count,
                "rate": count / totals[action_space] if totals[action_space] else 0.0,
            }
        output.append(record)
    return output


def build_analysis(
    *,
    cells: Sequence[Mapping[str, Any]],
    trial_rows_by_cell: Mapping[str, Sequence[Mapping[str, Any]]],
    context: Mapping[str, Any],
    run_summary_path: Path,
) -> dict[str, Any]:
    protocol = context["protocol"]
    analysis_cells = [
        {
            **row,
            "model_artifact_bytes": context["model_artifact_bytes_by_cell"][
                str(row["cell_id"])
            ],
        }
        for row in cells
    ]
    units = aggregate_cells_to_paired_units(
        analysis_cells, budgets=protocol.budgets
    )
    unit_auc_rows: list[dict[str, Any]] = []
    for unit in units:
        joint_auc, ee_auc, difference = unit_auc_pair(unit)
        unit_auc_rows.append(
            {
                "ladder_id": unit.ladder_id,
                "model_seed": int(unit.model_seed),
                "joint_auc": joint_auc,
                "ee_auc": ee_auc,
                "joint_minus_ee_auc": difference,
            }
        )
    bootstrap = paired_bootstrap_ci(
        units,
        n_bootstrap=int(protocol.data["uncertainty"]["bootstrap_replicates"]),
        confidence_level=float(protocol.data["uncertainty"]["confidence_level"]),
        seed=0,
    )
    paired_differences = success_differences_by_budget(units)
    budget_rows = _mean_by(
        analysis_cells,
        group_fields=("budget", "action_space"),
        value_fields=(
            "success_rate",
            "event_order_valid_rate",
            "physical_sanity_pass_rate",
            "joint_limit_clipped_step_rate",
            "infeasible_step_rate",
            "supervised_timestep_count",
            "training_wall_time_s",
            "rollout_wall_time_s",
            "model_bytes",
            "model_artifact_bytes",
            "peak_process_memory_bytes",
        ),
    )
    budget_lookup = {
        (int(row["budget"]), str(row["action_space"])): row for row in budget_rows
    }
    per_budget: list[dict[str, Any]] = []
    for index, budget in enumerate(protocol.budgets):
        joint = budget_lookup[(int(budget), "joint_delta")]
        ee = budget_lookup[(int(budget), "ee_tool_delta")]
        per_budget.append(
            {
                "budget": int(budget),
                "joint_delta": joint,
                "ee_tool_delta": ee,
                "joint_minus_ee_success_rate": paired_differences[
                    "mean_joint_minus_ee"
                ][index],
            }
        )

    variation = {
        "by_ladder": _mean_by(
            analysis_cells,
            group_fields=("ladder_id", "action_space"),
            value_fields=(
                "success_rate",
                "event_order_valid_rate",
                "physical_sanity_pass_rate",
            ),
        ),
        "by_model_seed": _mean_by(
            analysis_cells,
            group_fields=("model_seed", "action_space"),
            value_fields=(
                "success_rate",
                "event_order_valid_rate",
                "physical_sanity_pass_rate",
            ),
        ),
    }
    cost_by_action = _mean_by(
        analysis_cells,
        group_fields=("action_space",),
        value_fields=(
            "supervised_timestep_count",
            "training_wall_time_s",
            "rollout_wall_time_s",
            "model_bytes",
            "model_artifact_bytes",
            "peak_process_memory_bytes",
            "peak_process_memory_delta_bytes",
        ),
    )
    cost_totals: dict[str, Any] = {}
    for field in (
        "supervised_timestep_count",
        "training_wall_time_s",
        "rollout_wall_time_s",
        "model_bytes",
        "model_artifact_bytes",
    ):
        cost_totals[field] = sum(
            float(row.get(field) or 0.0) for row in analysis_cells
        )
    memory_values = [
        int(row["peak_process_memory_bytes"])
        for row in analysis_cells
        if row.get("peak_process_memory_bytes") is not None
    ]
    cost_totals["peak_process_memory_bytes_max"] = (
        max(memory_values) if memory_values else None
    )
    behavior = []
    for action_space in ACTION_SPACES:
        rows = [
            row
            for row in analysis_cells
            if row["action_space"] == action_space
        ]
        behavior.append(
            {
                "action_space": action_space,
                "cell_count": len(rows),
                "early_close_trials": sum(
                    int(row.get("early_close_trials") or 0) for row in rows
                ),
                "reopen_events": sum(
                    int(row.get("reopen_events") or 0) for row in rows
                ),
                "mean_joint_limit_clipped_step_rate": mean(
                    float(row.get("joint_limit_clipped_step_rate") or 0.0)
                    for row in rows
                ),
                "mean_infeasible_step_rate": mean(
                    float(row.get("infeasible_step_rate") or 0.0) for row in rows
                ),
            }
        )

    mean_joint_auc = mean(row["joint_auc"] for row in unit_auc_rows)
    mean_ee_auc = mean(row["ee_auc"] for row in unit_auc_rows)
    mean_difference = mean(row["joint_minus_ee_auc"] for row in unit_auc_rows)
    if bootstrap["ci_low"] > 0.0:
        conclusion = (
            "The registered comparison gives clear within-design evidence that "
            "joint-delta has higher demonstration efficiency in this system."
        )
        outcome = "joint_delta_higher"
    elif bootstrap["ci_high"] < 0.0:
        conclusion = (
            "The registered comparison gives clear within-design evidence that "
            "EE-tool-delta has higher demonstration efficiency in this system."
        )
        outcome = "ee_tool_delta_higher"
    else:
        conclusion = (
            "The study does not show a clear demonstration-efficiency difference "
            "under this design."
        )
        outcome = "inconclusive"

    return {
        "format": ANALYSIS_FORMAT,
        "study_id": "EFF-001",
        "status": "complete",
        "scope": {
            "task": "one MuJoCo pickup task",
            "controller": "one DLS controller integration",
            "policy_family": "frozen hybrid state-BC family",
            "eval_split": "development",
            "locked_evaluation_accessed": False,
            "protocol_v2_final_accessed": False,
        },
        "provenance": {
            "run_summary_path": str(run_summary_path.resolve()),
            "run_summary_sha256": context["run_summary_sha256"],
            "run_manifest_path": str(context["manifest_path"]),
            "run_manifest_sha256": context["manifest_sha256"],
            "execution_git_commit": context["execution_git_commit"],
            "protocol_path": str(protocol.path),
            "protocol_sha256": protocol.sha256,
            "recipe_hash": protocol.recipe_hash,
            "execution_source_identity": context["execution_source_identity"],
            "development_evaluation_identity": context["development_identity"],
        },
        "integrity": {
            "passed": True,
            "cell_count": len(cells),
            "rollout_count": sum(int(row["n_trials"]) for row in cells),
            "paired_cell_key_count": 75,
            "paired_auc_unit_count": len(unit_auc_rows),
            "development_only": True,
            "non_efficacy_smoke": False,
            "locked_evaluation_claimed_by_analyzed_run": False,
            "protocol_v2_final_claimed_by_analyzed_run": False,
            "limitation": (
                "This gate proves that the analyzed run uses the development split. "
                "It does not prove that no unrelated file was created elsewhere."
            ),
        },
        "primary_result": {
            "mean_joint_normalized_auc": mean_joint_auc,
            "mean_ee_normalized_auc": mean_ee_auc,
            "mean_joint_minus_ee_auc": mean_difference,
            "crossed_factor_paired_ci": bootstrap,
            "paired_unit_auc_values": unit_auc_rows,
            "outcome": outcome,
            "conclusion": conclusion,
        },
        "per_budget": per_budget,
        "variation": variation,
        "failure_categories": _failure_summary(
            analysis_cells, trial_rows_by_cell
        ),
        "behavior_and_constraint_exposure": behavior,
        "costs": {
            "by_action_space": cost_by_action,
            "totals": cost_totals,
        },
        "limitations": [
            "The study uses one simulated pickup task and one robot model.",
            "The study uses one DLS controller integration and one BC policy family.",
            "The force gates are simulation sanity checks, not hardware-calibrated limits.",
            "The study uses three nested demo ladders and five model seeds.",
            "The nested data subsets are correlated.",
            "The study does not include learned pick-place, controller replication, vision BC, language, or VLA.",
            "Locked evaluation and the protocol-v2 final holdout were not accessed.",
        ],
    }


def _csv_text(analysis: Mapping[str, Any]) -> str:
    buffer = io.StringIO(newline="")
    fieldnames = [
        "budget",
        "action_space",
        "success_rate",
        "joint_minus_ee_success_rate",
        "event_order_valid_rate",
        "physical_sanity_pass_rate",
        "joint_limit_clipped_step_rate",
        "infeasible_step_rate",
        "supervised_timestep_count",
        "training_wall_time_s",
        "rollout_wall_time_s",
        "model_bytes",
        "model_artifact_bytes",
        "peak_process_memory_bytes",
    ]
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    for budget_record in analysis["per_budget"]:
        for action_space in ACTION_SPACES:
            source = budget_record[action_space]
            writer.writerow(
                {
                    "budget": budget_record["budget"],
                    "action_space": action_space,
                    "success_rate": source["success_rate"],
                    "joint_minus_ee_success_rate": budget_record[
                        "joint_minus_ee_success_rate"
                    ],
                    "event_order_valid_rate": source["event_order_valid_rate"],
                    "physical_sanity_pass_rate": source[
                        "physical_sanity_pass_rate"
                    ],
                    "joint_limit_clipped_step_rate": source[
                        "joint_limit_clipped_step_rate"
                    ],
                    "infeasible_step_rate": source["infeasible_step_rate"],
                    "supervised_timestep_count": source[
                        "supervised_timestep_count"
                    ],
                    "training_wall_time_s": source["training_wall_time_s"],
                    "rollout_wall_time_s": source["rollout_wall_time_s"],
                    "model_bytes": source["model_bytes"],
                    "model_artifact_bytes": source[
                        "model_artifact_bytes"
                    ],
                    "peak_process_memory_bytes": source[
                        "peak_process_memory_bytes"
                    ],
                }
            )
    return buffer.getvalue()


def _escape_xml(value: Any) -> str:
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _line_svg(
    *,
    title: str,
    x_labels: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], str]],
    y_label: str,
    y_min: float = 0.0,
    y_max: float = 1.0,
) -> str:
    width, height = 900, 520
    left, right, top, bottom = 90, 40, 65, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width / 2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="22">{_escape_xml(title)}</text>',
    ]
    for tick in range(6):
        value = y_min + (y_max - y_min) * tick / 5
        y = top + plot_h * (1 - tick / 5)
        lines.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width-right}" y2="{y:.2f}" stroke="#dddddd"/>'
        )
        lines.append(
            f'<text x="{left-12}" y="{y+5:.2f}" text-anchor="end" font-family="sans-serif" font-size="13">{value:.2f}</text>'
        )
    lines.append(
        f'<text x="22" y="{top + plot_h/2}" transform="rotate(-90 22 {top + plot_h/2})" text-anchor="middle" font-family="sans-serif" font-size="14">{_escape_xml(y_label)}</text>'
    )
    x_positions = [
        left + (plot_w * index / max(1, len(x_labels) - 1))
        for index in range(len(x_labels))
    ]
    for x, label in zip(x_positions, x_labels):
        lines.append(
            f'<text x="{x:.2f}" y="{height-bottom+28}" text-anchor="middle" font-family="sans-serif" font-size="13">{_escape_xml(label)}</text>'
        )
    for series_index, (name, values, color) in enumerate(series):
        points = []
        for x, value in zip(x_positions, values):
            clipped = min(y_max, max(y_min, float(value)))
            y = top + plot_h * (1 - (clipped - y_min) / (y_max - y_min))
            points.append((x, y))
        point_text = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
        lines.append(
            f'<polyline points="{point_text}" fill="none" stroke="{color}" stroke-width="3"/>'
        )
        for x, y in points:
            lines.append(
                f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4" fill="{color}"/>'
            )
        legend_x = left + series_index * 230
        lines.append(
            f'<line x1="{legend_x}" y1="{height-24}" x2="{legend_x+28}" y2="{height-24}" stroke="{color}" stroke-width="3"/>'
        )
        lines.append(
            f'<text x="{legend_x+36}" y="{height-19}" font-family="sans-serif" font-size="13">{_escape_xml(name)}</text>'
        )
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _bar_svg(
    *,
    title: str,
    categories: Sequence[str],
    joint_values: Sequence[float],
    ee_values: Sequence[float],
    y_label: str,
) -> str:
    width, height = 1000, 560
    left, right, top, bottom = 90, 40, 65, 125
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max([1.0, *joint_values, *ee_values])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="32" text-anchor="middle" font-family="sans-serif" font-size="22">{_escape_xml(title)}</text>',
    ]
    group_w = plot_w / max(1, len(categories))
    bar_w = group_w * 0.32
    for index, (category, joint, ee) in enumerate(
        zip(categories, joint_values, ee_values)
    ):
        center = left + group_w * (index + 0.5)
        for offset, value, color in (
            (-bar_w, joint, "#3568a8"),
            (0.0, ee, "#d36b35"),
        ):
            bar_h = plot_h * float(value) / maximum
            x = center + offset
            y = top + plot_h - bar_h
            lines.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{color}"/>'
            )
        lines.append(
            f'<text x="{center:.2f}" y="{height-bottom+22}" text-anchor="middle" transform="rotate(32 {center:.2f} {height-bottom+22})" font-family="sans-serif" font-size="12">{_escape_xml(category)}</text>'
        )
    lines.extend(
        [
            f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#333"/>',
            f'<text x="22" y="{top+plot_h/2}" transform="rotate(-90 22 {top+plot_h/2})" text-anchor="middle" font-family="sans-serif" font-size="14">{_escape_xml(y_label)}</text>',
            f'<rect x="{left}" y="{height-28}" width="18" height="12" fill="#3568a8"/><text x="{left+26}" y="{height-17}" font-family="sans-serif" font-size="13">joint_delta</text>',
            f'<rect x="{left+160}" y="{height-28}" width="18" height="12" fill="#d36b35"/><text x="{left+186}" y="{height-17}" font-family="sans-serif" font-size="13">ee_tool_delta</text>',
            "</svg>",
        ]
    )
    return "\n".join(lines) + "\n"


def _figure_payloads(analysis: Mapping[str, Any]) -> dict[str, bytes]:
    budgets = [str(row["budget"]) for row in analysis["per_budget"]]

    def values(field: str, action_space: str) -> list[float]:
        return [
            float(row[action_space][field]) for row in analysis["per_budget"]
        ]

    failure = analysis["failure_categories"]
    variation_rows = [
        *analysis["variation"]["by_ladder"],
        *analysis["variation"]["by_model_seed"],
    ]
    variation_labels = [
        str(row.get("ladder_id", f"seed {row.get('model_seed')}"))
        for row in variation_rows
        if row["action_space"] == "joint_delta"
    ]
    variation_joint = [
        float(row["success_rate"])
        for row in variation_rows
        if row["action_space"] == "joint_delta"
    ]
    variation_ee = [
        float(row["success_rate"])
        for row in variation_rows
        if row["action_space"] == "ee_tool_delta"
    ]
    payloads = {
        "01_success_curve.svg": _line_svg(
            title="EFF-001 Mean Success Curve",
            x_labels=budgets,
            series=(
                ("joint_delta", values("success_rate", "joint_delta"), "#3568a8"),
                (
                    "ee_tool_delta",
                    values("success_rate", "ee_tool_delta"),
                    "#d36b35",
                ),
            ),
            y_label="Success rate",
        ),
        "02_joint_minus_ee_by_budget.svg": _line_svg(
            title="EFF-001 Joint Minus EE Success Difference",
            x_labels=budgets,
            series=(
                (
                    "joint minus EE",
                    [
                        float(row["joint_minus_ee_success_rate"])
                        for row in analysis["per_budget"]
                    ],
                    "#6b4ba1",
                ),
            ),
            y_label="Success-rate difference",
            y_min=-1.0,
            y_max=1.0,
        ),
        "03_event_order_curve.svg": _line_svg(
            title="EFF-001 Event-Order Rate",
            x_labels=budgets,
            series=(
                (
                    "joint_delta",
                    values("event_order_valid_rate", "joint_delta"),
                    "#3568a8",
                ),
                (
                    "ee_tool_delta",
                    values("event_order_valid_rate", "ee_tool_delta"),
                    "#d36b35",
                ),
            ),
            y_label="Event-order-valid rate",
        ),
        "04_physical_sanity_curve.svg": _line_svg(
            title="EFF-001 Physical-Sanity Rate",
            x_labels=budgets,
            series=(
                (
                    "joint_delta",
                    values("physical_sanity_pass_rate", "joint_delta"),
                    "#3568a8",
                ),
                (
                    "ee_tool_delta",
                    values("physical_sanity_pass_rate", "ee_tool_delta"),
                    "#d36b35",
                ),
            ),
            y_label="Physical-sanity-pass rate",
        ),
        "05_failure_categories.svg": _bar_svg(
            title="EFF-001 Recorded Outcome Categories",
            categories=[str(row["failure_category"]) for row in failure],
            joint_values=[
                float(row["joint_delta"]["count"]) for row in failure
            ],
            ee_values=[
                float(row["ee_tool_delta"]["count"]) for row in failure
            ],
            y_label="Trial count",
        ),
        "06_ladder_seed_variation.svg": _line_svg(
            title="EFF-001 Ladder and Seed Variation",
            x_labels=variation_labels,
            series=(
                ("joint_delta", variation_joint, "#3568a8"),
                ("ee_tool_delta", variation_ee, "#d36b35"),
            ),
            y_label="Mean success rate",
        ),
    }
    return {name: text.encode("utf-8") for name, text in payloads.items()}


def _markdown_results(analysis: Mapping[str, Any]) -> str:
    primary = analysis["primary_result"]
    ci = primary["crossed_factor_paired_ci"]
    lines = [
        "# EFF-001 Demonstration-Efficiency Results",
        "",
        "## Primary Result",
        "",
        primary["conclusion"],
        "",
        f"- Mean joint normalized AUC: `{primary['mean_joint_normalized_auc']:.6f}`.",
        f"- Mean EE normalized AUC: `{primary['mean_ee_normalized_auc']:.6f}`.",
        f"- Mean joint-minus-EE AUC: `{primary['mean_joint_minus_ee_auc']:.6f}`.",
        f"- Crossed-factor paired 95% interval: `[{ci['ci_low']:.6f}, {ci['ci_high']:.6f}]`.",
        "- Integrity: 150 cells and 3,600 development rollouts passed.",
        "- Locked evaluation and the protocol-v2 final holdout were not accessed.",
        "",
        "## Success By Demo Budget",
        "",
        "| Demos | Joint | EE | Joint minus EE | Event order joint / EE | Physical sanity joint / EE |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in analysis["per_budget"]:
        joint = row["joint_delta"]
        ee = row["ee_tool_delta"]
        lines.append(
            f"| {row['budget']} | {joint['success_rate']:.4f} | "
            f"{ee['success_rate']:.4f} | "
            f"{row['joint_minus_ee_success_rate']:.4f} | "
            f"{joint['event_order_valid_rate']:.4f} / "
            f"{ee['event_order_valid_rate']:.4f} | "
            f"{joint['physical_sanity_pass_rate']:.4f} / "
            f"{ee['physical_sanity_pass_rate']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## Paired AUC Units",
            "",
            "| Ladder | Seed | Joint AUC | EE AUC | Joint minus EE |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in primary["paired_unit_auc_values"]:
        lines.append(
            f"| {row['ladder_id']} | {row['model_seed']} | "
            f"{row['joint_auc']:.6f} | {row['ee_auc']:.6f} | "
            f"{row['joint_minus_ee_auc']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "This result applies to one MuJoCo pickup task, one DLS controller "
            "integration, and one frozen hybrid state-BC family. It does not "
            "establish a universal ranking of robot action spaces.",
            "",
            "The integrity gate proves that the analyzed run uses only the "
            "development split. It cannot prove that no unrelated file was "
            "created elsewhere.",
            "",
        ]
    )
    lines.extend(
        [
            "## Behavior And Controller-Constraint Exposure",
            "",
            "| Action space | Early-close trials | Reopen events | Joint-limit step rate | Infeasible step rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in analysis["behavior_and_constraint_exposure"]:
        lines.append(
            f"| {row['action_space']} | {row['early_close_trials']} | "
            f"{row['reopen_events']} | "
            f"{row['mean_joint_limit_clipped_step_rate']:.6f} | "
            f"{row['mean_infeasible_step_rate']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Recorded Outcome Categories",
            "",
            "| Category | Joint count | EE count | Joint rate | EE rate |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in analysis["failure_categories"]:
        lines.append(
            f"| {row['failure_category']} | {row['joint_delta']['count']} | "
            f"{row['ee_tool_delta']['count']} | "
            f"{row['joint_delta']['rate']:.6f} | "
            f"{row['ee_tool_delta']['rate']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Ladder Variation",
            "",
            "| Ladder | Action space | Mean success | Event order | Physical sanity |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in analysis["variation"]["by_ladder"]:
        lines.append(
            f"| {row['ladder_id']} | {row['action_space']} | "
            f"{row['success_rate']:.6f} | "
            f"{row['event_order_valid_rate']:.6f} | "
            f"{row['physical_sanity_pass_rate']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Model-Seed Variation",
            "",
            "| Seed | Action space | Mean success | Event order | Physical sanity |",
            "|---:|---|---:|---:|---:|",
        ]
    )
    for row in analysis["variation"]["by_model_seed"]:
        lines.append(
            f"| {row['model_seed']} | {row['action_space']} | "
            f"{row['success_rate']:.6f} | "
            f"{row['event_order_valid_rate']:.6f} | "
            f"{row['physical_sanity_pass_rate']:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Compute And Data Cost",
            "",
            "| Action space | Mean supervised timesteps | Mean train time (s) | Mean rollout time (s) | Mean full model bytes | Descriptor bytes | Mean peak memory (bytes) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in analysis["costs"]["by_action_space"]:
        memory = row["peak_process_memory_bytes"]
        memory_text = "not available" if memory is None else f"{memory:.0f}"
        lines.append(
            f"| {row['action_space']} | "
            f"{row['supervised_timestep_count']:.2f} | "
            f"{row['training_wall_time_s']:.6f} | "
            f"{row['rollout_wall_time_s']:.6f} | "
            f"{row['model_artifact_bytes']:.2f} | "
            f"{row['model_bytes']:.2f} | {memory_text} |"
        )
    lines.append("")
    return "\n".join(lines)


def finalize_primary_run(
    *,
    run_summary_path: Path,
    protocol_path: Path,
    registration_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    """Validate and finalize a complete primary run.

    On failure, only the machine-readable integrity report is written.
    """

    run_summary_path = run_summary_path.resolve()
    output_dir = output_dir.resolve()
    try:
        _, cells, trials, context = validate_primary_run(
            run_summary_path=run_summary_path,
            protocol_path=protocol_path,
            registration_path=registration_path,
        )
    except IntegrityError as exc:
        report = {
            "format": INTEGRITY_FORMAT,
            "study_id": "EFF-001",
            "passed": False,
            "issues": list(exc.issues),
            "scientific_results_written": False,
        }
        _write_bytes(
            output_dir / "efficiency_integrity_report.json", _json_bytes(report)
        )
        raise

    integrity = {
        "format": INTEGRITY_FORMAT,
        "study_id": "EFF-001",
        "passed": True,
        "issues": [],
        "scientific_results_written": True,
        "cell_count": EXPECTED_CELL_COUNT,
        "rollout_count": EXPECTED_ROLLOUT_COUNT,
        "paired_cell_key_count": 75,
        "paired_auc_unit_count": 15,
        "protocol_sha256": context["protocol"].sha256,
        "recipe_hash": context["protocol"].recipe_hash,
        "execution_source_identity": context["execution_source_identity"],
        "development_evaluation_identity": context["development_identity"],
        "locked_evaluation_claimed_by_analyzed_run": False,
        "protocol_v2_final_claimed_by_analyzed_run": False,
        "scope_limit": (
            "This report proves that the analyzed run uses only the development "
            "split. It does not prove that no unrelated file was created elsewhere."
        ),
    }
    analysis = build_analysis(
        cells=cells,
        trial_rows_by_cell=trials,
        context=context,
        run_summary_path=run_summary_path,
    )
    payloads: dict[str, bytes] = {
        "efficiency_analysis.json": _json_bytes(analysis),
        "efficiency_integrity_report.json": _json_bytes(integrity),
        "efficiency_results.md": _markdown_results(analysis).encode("utf-8"),
        "efficiency_curve.csv": _csv_text(analysis).encode("utf-8"),
        **_figure_payloads(analysis),
    }
    for name, content in payloads.items():
        _write_bytes(output_dir / name, content)

    indexed_inputs = [
        run_summary_path,
        Path(context["manifest_path"]),
        Path(context["protocol"].path),
        Path(registration_path).resolve(),
    ]
    raw_artifact_paths: set[Path] = set(context["model_component_paths"])
    raw_artifact_paths.update(context["demo_source_paths"])
    for cell in cells:
        for field in ("model_path", "trials_path"):
            raw_artifact_paths.add(
                _resolve_artifact_path(
                    str(cell[field]), run_summary_path=run_summary_path
                )
            )
        cell_root = _resolve_artifact_path(
            str(cell["trials_path"]), run_summary_path=run_summary_path
        ).parent
        for name in ("cell_manifest.json", "cell_summary.json"):
            candidate = cell_root / name
            if candidate.is_file():
                raw_artifact_paths.add(candidate)
    demo_manifest = run_summary_path.parents[1] / "demo_pool" / "manifest.json"
    if demo_manifest.is_file():
        raw_artifact_paths.add(demo_manifest)
    input_records = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "role": "input",
        }
        for path in indexed_inputs
    ]
    output_records = [
        {
            "path": name,
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
            "role": "analysis_output",
        }
        for name, content in sorted(payloads.items())
    ]
    independent_recompute = output_dir / "independent_primary_recompute.json"
    if independent_recompute.is_file():
        output_records.append(
            {
                "path": independent_recompute.name,
                "bytes": independent_recompute.stat().st_size,
                "sha256": sha256_file(independent_recompute),
                "role": "independent_verification_output",
            }
        )
    raw_records = [
        {
            "path": str(path),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "role": "raw_experiment_artifact",
        }
        for path in sorted(raw_artifact_paths)
    ]
    artifact_index = {
        "format": ARTIFACT_INDEX_FORMAT,
        "study_id": "EFF-001",
        "raw_artifact_root": str(run_summary_path.parents[1]),
        "warning": (
            "Raw models and trial logs are excluded from Git. This index does not "
            "create a second archive."
        ),
        "artifacts": [*input_records, *raw_records, *output_records],
    }
    _write_bytes(
        output_dir / "artifact_index.json", _json_bytes(artifact_index)
    )
    return analysis
