"""Validate a prediction CSV, optionally submit it, and reconcile its scoring status."""

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from dataset import (
    COMPETITION, CSV_FIELDS, SUBMISSION_NAME, digest, load_dataset, roots, valid_box, write_json,
)

EXPECTED_TEAM = "PillBox4"
MESSAGE_PREFIX = "pillbox4 - dummy submission for format and scoring check"


def validate(path: Path, dataset, dummy: bool):
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Expected CSV header {','.join(CSV_FIELDS)}")
        annotation_ids = set()
        image_counts = Counter()
        for line, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {line}")
            try:
                annotation_id = int(row["annotation_id"])
                image_id = int(row["image_id"])
                category_id = int(row["category_id"])
                box = tuple(float(row[key]) for key in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
                score = float(row["score"])
            except ValueError as error:
                raise ValueError(f"Invalid numeric value on CSV row {line}") from error
            if annotation_id in annotation_ids:
                raise ValueError(f"Duplicate annotation_id {annotation_id}")
            annotation_ids.add(annotation_id)
            if image_id not in dataset.test or category_id not in dataset.categories:
                raise ValueError(f"Unknown image or class on CSV row {line}")
            if not valid_box(box, dataset.test[image_id]) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError(f"Invalid box or score on CSV row {line}")
            image_counts[image_id] += 1
            if image_counts[image_id] > (1 if dummy else 4):
                raise ValueError(f"Too many predictions for image {image_id}")
        missing = set(dataset.test) - image_counts.keys()
        if missing:
            raise ValueError(f"Missing {len(missing)} test image IDs: {sorted(missing)[:8]}")
    return len(annotation_ids)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def reconcile(api, state_path: Path, state: dict):
    records = api.competition_submissions(COMPETITION, page_size=100) or []
    if state.get("submission_ref"):
        matches = [entry for entry in records if entry is not None and entry.ref == state["submission_ref"]]
    else:
        matches = [
            entry for entry in records
            if entry is not None and entry.description == state["message"] and entry.file_name == state["file"]
        ]
    if len(matches) > 1:
        raise ValueError("Multiple submissions match this run. Review them in Kaggle before proceeding.")
    if not matches:
        return None
    entry = matches[0]
    state.update(
        submission_ref=entry.ref, kaggle_status=entry.status.name,
        team=entry.team_name, public_score=None if entry.public_score == "" else entry.public_score,
        error=entry.error_description or None, checked_at=utc_now(),
    )
    state["state"] = {"COMPLETE": "scored", "ERROR": "error"}.get(entry.status.name, "submitted")
    if entry.team_name and entry.team_name != EXPECTED_TEAM:
        state["state"] = "unexpected_team"
    write_json(state_path, state)
    return state["state"]


def remote_operation(args, path: Path):
    # Validation mode must remain usable without credentials.
    from kaggle import api

    if args.submit:
        active = api.get_config_value("username")
        if not args.expected_account or not active or active.casefold() != args.expected_account.casefold():
            raise ValueError("The authenticated Kaggle account must match --expected-account verified in the team UI.")
        state_path = args.run_dir / "submission_status.json"
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", args.run_dir.resolve().name):
            raise ValueError("Use a unique lowercase run directory name with letters, digits and hyphens")
        purpose = MESSAGE_PREFIX
        if args.csv is not None:
            purpose = f"pillbox4 - {args.purpose or 'model predictions'}"
        message = f"{purpose} - {args.run_dir.resolve().name}"
        state = {
            "state": "attempted", "attempted_at": utc_now(), "competition": COMPETITION,
            "message": message, "file": path.name, "sha256": digest(path),
        }
        try:
            with state_path.open("x", encoding="utf-8") as destination:
                json.dump(state, destination, indent=2)
                destination.write("\n")
        except FileExistsError as error:
            raise ValueError("This run already has a submission attempt. Use --status before considering a new run.") from error
        response = api.competition_submit(str(path), message, COMPETITION, quiet=True)
        if response.ref:
            state.update(state="submitted", submission_ref=response.ref)
        write_json(state_path, state)
        print(f"Kaggle submission ref: {state.get('submission_ref', 'not returned; checking history')}")
    else:
        state_path = args.run_dir / "submission_status.json"
        state = json.loads(state_path.read_text(encoding="utf-8"))
        if state.get("sha256") != digest(path):
            raise ValueError("The CSV no longer matches the recorded submission checksum")

    deadline = time.monotonic() + args.wait_seconds
    while True:
        current = reconcile(api, state_path, state)
        if current in ("scored", "error", "unexpected_team") or time.monotonic() >= deadline:
            break
        time.sleep(min(15, max(0, deadline - time.monotonic())))
    print(f"Submission state: {state['state']} | Public score: {state.get('public_score')}")
    if state["state"] in ("error", "unexpected_team", "attempted"):
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser)
    parser.add_argument("--csv", type=Path, help="CSV path. Defaults to the dummy CSV in the run directory.")
    parser.add_argument("--class-map", type=Path, help="Reviewed model class_map.json for an expanded label set")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--submit", action="store_true", help="Create one real Kaggle submission")
    mode.add_argument("--status", action="store_true", help="Read the existing attempt without submitting")
    parser.add_argument("--purpose", help="Submission purpose for a model CSV, e.g. YOLO26n test inference")
    parser.add_argument("--expected-account", help="Kaggle username whose team was checked in the team UI")
    parser.add_argument("--wait-seconds", type=int, default=0, help="Maximum time to wait for scoring")
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("Specify a nonnegative wait time")
    if args.purpose is not None and (not args.submit or args.csv is None or not args.purpose.strip()):
        parser.error("--purpose requires --submit and --csv and must contain text")
    path = args.csv or args.run_dir / SUBMISSION_NAME
    dataset = load_dataset(args.data_root)
    if args.class_map is not None:
        if args.csv is None:
            parser.error("--class-map requires --csv")
        classes = json.loads(args.class_map.read_text(encoding="utf-8"))
        if (not isinstance(classes, list) or not all(type(c) is int and c > 0 for c in classes)
                or len(classes) != len(set(classes)) or not set(dataset.categories).issubset(classes)):
            parser.error("Expected unique class IDs including every official category")
        dataset.categories = {c: dataset.categories.get(c, str(c)) for c in classes}
    count = validate(path, dataset, dummy=args.csv is None)
    print(f"Validated {count} rows covering {len(dataset.test)} test images")
    if args.submit or args.status:
        if args.submit and (len(dataset.train), len(dataset.test)) != (232, 842):
            raise ValueError("Official counts differ from 232 training and 842 test images. Review the dataset first.")
        return remote_operation(args, path)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        sys.exit(str(error))
