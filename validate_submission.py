#!/usr/bin/env python3
"""Public format/ID validation only. No ground truth or leaderboard score."""

import argparse
import json
import math
from pathlib import Path

MAX_BYTES = 10 * 1024 * 1024


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def invalid_constant(value):
    raise ValueError(f"Invalid JSON number: {value}")


def validate_submission(path, panoramas):
    with open(path, "rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("Submission exceeds 10 MiB")
    data = json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique_object,
        parse_constant=invalid_constant,
    )
    if not isinstance(data, dict) or not data:
        raise ValueError("Submission must be a nonempty JSON object")
    paths = [
        p
        for p in Path(panoramas).rglob("*")
        if p.is_file() and p.suffix.lower() == ".png"
    ]
    ids = {p.name for p in paths}
    if not ids or len(ids) != len(paths):
        raise ValueError("No panorama PNGs or duplicate basenames")
    if set(data) != ids:
        raise ValueError(
            f"ID mismatch: {len(ids - set(data))} missing, "
            f"{len(set(data) - ids)} unexpected"
        )
    for image_id, entry in data.items():
        if not isinstance(entry, dict) or set(entry) != {"x", "y"}:
            raise ValueError(f"{image_id}: expected exactly x and y")
        for value in entry.values():
            if type(value) not in (int, float):
                raise ValueError(
                    f"{image_id}: coordinates must be numeric, not booleans"
                )
            try:
                finite = math.isfinite(float(value))
            except (OverflowError, ValueError):
                finite = False
            if not finite:
                raise ValueError(f"{image_id}: coordinates must be finite")
    return len(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("submission", type=Path)
    parser.add_argument("--panoramas", required=True, type=Path)
    args = parser.parse_args()
    try:
        count = validate_submission(args.submission, args.panoramas)
    except (ValueError, OSError, UnicodeError, RecursionError) as exc:
        parser.exit(1, f"Validation failed: {exc}\n")
    print(f"Validation passed: {count} panorama predictions. No accuracy evaluated.")
