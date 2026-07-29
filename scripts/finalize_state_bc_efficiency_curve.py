#!/usr/bin/env python3
"""Finalize a complete registered EFF-001 development primary curve."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analysis.efficiency_finalizer import IntegrityError, finalize_primary_run
from svla.efficiency.protocol import EFFICIENCY_PROTOCOL_PATH


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and finalize the complete EFF-001 development primary curve. "
            "This command does not train or evaluate a policy."
        )
    )
    parser.add_argument(
        "--run-summary",
        type=Path,
        required=True,
        help="Path to primary-curve/efficiency_run_summary.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=EFFICIENCY_PROTOCOL_PATH,
    )
    parser.add_argument(
        "--registration",
        type=Path,
        default=PROJECT_ROOT
        / "evidence"
        / "state_bc_efficiency_curve_registration.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <run-summary-directory>/analysis",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else args.run_summary.resolve().parent / "analysis"
    )
    try:
        analysis = finalize_primary_run(
            run_summary_path=args.run_summary,
            protocol_path=args.protocol,
            registration_path=args.registration,
            output_dir=output_dir,
        )
    except IntegrityError as exc:
        for issue in exc.issues:
            print(f"INTEGRITY_ERROR: {issue}", file=sys.stderr)
        raise SystemExit(2) from None
    primary = analysis["primary_result"]
    ci = primary["crossed_factor_paired_ci"]
    print("EFF-001 integrity gate passed: 150 cells, 3,600 rollouts")
    print(
        "AUC joint={:.6f} EE={:.6f} difference={:.6f} CI=[{:.6f}, {:.6f}]".format(
            primary["mean_joint_normalized_auc"],
            primary["mean_ee_normalized_auc"],
            primary["mean_joint_minus_ee_auc"],
            ci["ci_low"],
            ci["ci_high"],
        )
    )
    print(f"wrote {output_dir.resolve()}")


if __name__ == "__main__":
    main()
