"""Generate deterministic dummy detections using only the official training labels."""

import argparse
import csv
import io
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import median

from dataset import CSV_FIELDS, SUBMISSION_NAME, load_dataset, roots, write_atomic


def generate(data_root: Path, run_dir: Path):
    dataset = load_dataset(data_root)
    boxes = [(dataset.train[key], box) for key, group in dataset.boxes.items() for box in group]
    counts = Counter(box.category_id for _, box in boxes)
    if not counts:
        raise ValueError("No valid training boxes are available for the dummy prediction")
    category_id = min(counts, key=lambda key: (-counts[key], key))
    ratios = [
        (
            Fraction(str(box.x)) / image.width, Fraction(str(box.y)) / image.height,
            Fraction(str(box.width)) / image.width, Fraction(str(box.height)) / image.height,
        )
        for image, box in boxes if box.category_id == category_id
    ]
    xratio, yratio, wratio, hratio = [median(values) for values in zip(*ratios)]
    rows = io.StringIO(newline="")
    writer = csv.writer(rows, lineterminator="\n")
    writer.writerow(CSV_FIELDS)
    for annotation_id, (image_id, image) in enumerate(sorted(dataset.test.items()), start=1):
        x = min(image.width - 1, round(xratio * image.width))
        y = min(image.height - 1, round(yratio * image.height))
        w = max(1, min(image.width - x, round(wratio * image.width)))
        h = max(1, min(image.height - y, round(hratio * image.height)))
        writer.writerow((annotation_id, image_id, category_id, x, y, w, h, "0.50"))
    output = run_dir / SUBMISSION_NAME
    contents = rows.getvalue().encode("utf-8")
    if (run_dir / "submission_status.json").exists() and (not output.exists() or output.read_bytes() != contents):
        raise ValueError("This run has a submission record. Generate a changed CSV in a new run directory.")
    write_atomic(output, contents)
    print(f"Dummy category: {category_id} | Test predictions: {len(dataset.test)} | CSV: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser)
    args = parser.parse_args()
    generate(args.data_root, args.run_dir)
