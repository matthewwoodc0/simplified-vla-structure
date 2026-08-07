#!/usr/bin/env python3
"""Package the frozen EFF-001 raw records for an external archive.

This command reads completed artifacts. It does not train or evaluate a policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "outputs" / "state_bc_efficiency_curve_primary"
DEFAULT_ARCHIVE = Path("/private/tmp/so101-action-space-benchmark-eff001-raw-v1.tar.gz")
DEFAULT_MANIFEST = PROJECT_ROOT / "evidence" / "raw" / "manifest.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False).encode("utf-8") + b"\n"


def _inventory(source: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(candidate for candidate in source.rglob("*") if candidate.is_file()):
        records.append(
            {
                "path": path.relative_to(source).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256_file(path),
            }
        )
    return records


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Package frozen EFF-001 raw evidence.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args(argv)

    source = args.source.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"raw evidence directory not found: {source}")
    records = _inventory(source)
    content_digest = hashlib.sha256(_json_bytes(records)).hexdigest()

    archive_record: dict[str, Any] = {
        "filename": args.archive.name,
        "bytes": None,
        "sha256": None,
        "created": False,
    }
    if not args.inventory_only:
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.archive, mode="w:gz", compresslevel=6) as archive:
            archive.add(source, arcname="state_bc_efficiency_curve_primary", recursive=True)
        archive_record = {
            "filename": args.archive.name,
            "bytes": args.archive.stat().st_size,
            "sha256": _sha256_file(args.archive),
            "created": True,
        }

    manifest = {
        "format": "so101_eff_001_raw_archive_manifest_v1",
        "study_id": "EFF-001",
        "status": "complete_local_record",
        "source_directory": "outputs/state_bc_efficiency_curve_primary",
        "file_count": len(records),
        "uncompressed_bytes": sum(int(row["bytes"]) for row in records),
        "content_inventory_sha256": content_digest,
        "archive": archive_record,
        "external_archive": {
            "status": "pending_upload",
            "provider": None,
            "url": None,
            "doi": None,
        },
        "license": "CC-BY-4.0",
        "scope": (
            "Frozen EFF-001 development run only. Locked evaluation and the "
            "protocol-v2 final holdout are not included."
        ),
        "files": records,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_bytes(_json_bytes(manifest))
    print(f"wrote {args.manifest} ({len(records)} files)")
    if archive_record["created"]:
        print(
            f"wrote {args.archive} ({archive_record['bytes']} bytes, "
            f"sha256={archive_record['sha256']})"
        )


if __name__ == "__main__":
    main()
