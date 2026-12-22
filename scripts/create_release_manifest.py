"""Create checksums and metadata for a versioned synthetic-data archive."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--exclude", action="append", default=[])
    args = parser.parse_args()

    root = args.archive_root.resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    excluded = set(args.exclude)
    rows = []
    suffix_counts: Counter[str] = Counter()

    for path in sorted(item for item in root.rglob("*") if item.is_file()):
        relative = path.relative_to(root).as_posix()
        if any(path.match(pattern) or relative.startswith(pattern.rstrip("/")) for pattern in excluded):
            continue
        suffix = path.suffix.lower() or "[no extension]"
        suffix_counts[suffix] += 1
        rows.append(
            {
                "relative_path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
                "suffix": suffix,
            }
        )

    manifest = output / "release_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=("relative_path", "size_bytes", "sha256", "suffix"))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "archive_root_name": root.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(rows),
        "total_size_bytes": sum(row["size_bytes"] for row in rows),
        "files_by_suffix": dict(sorted(suffix_counts.items())),
        "field_observations_included": False,
    }
    (output / "release_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Manifest: {manifest}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
