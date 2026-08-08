"""Tests for the compact public EFF-001 verifier."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from scripts.verify_public_result import (
    DEFAULT_EVIDENCE,
    DEFAULT_MANIFEST,
    DEFAULT_RESULT,
    PublicEvidenceError,
    load_and_validate,
)


def test_tracked_public_evidence_recomputes_registered_result():
    _, analysis = load_and_validate(
        evidence_path=DEFAULT_EVIDENCE,
        manifest_path=DEFAULT_MANIFEST,
        result_path=DEFAULT_RESULT,
    )
    primary = analysis["primary_result"]
    assert primary["mean_joint_normalized_auc"] == pytest.approx(0.6243055555555556)
    assert primary["mean_ee_normalized_auc"] == pytest.approx(0.3701388888888889)
    assert primary["mean_joint_minus_ee_auc"] == pytest.approx(0.25416666666666665)
    assert primary["crossed_factor_paired_ci"]["ci_low"] == pytest.approx(0.14895833333333328)
    assert primary["crossed_factor_paired_ci"]["ci_high"] == pytest.approx(0.353125)


def test_tampered_public_evidence_is_rejected(tmp_path: Path):
    with gzip.open(DEFAULT_EVIDENCE, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    payload["cells"][0]["success_count"] += 1
    evidence_path = tmp_path / "tampered.json.gz"
    with gzip.open(evidence_path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True)
    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8"))
    manifest["bytes"] = evidence_path.stat().st_size
    manifest["sha256"] = hashlib.sha256(evidence_path.read_bytes()).hexdigest()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PublicEvidenceError, match="success count"):
        load_and_validate(
            evidence_path=evidence_path,
            manifest_path=manifest_path,
            result_path=DEFAULT_RESULT,
        )
