"""Audit images and COCO labels and produce a contact sheet."""

import argparse
import csv
import io
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw

from dataset import Dataset, environment, load_dataset, roots, write_atomic, write_json


def contact_sheet(dataset: Dataset, target: Path):
    relative_paths = sorted(dataset.boxes, key=lambda path: (-len(dataset.boxes[path]), path))[:6]
    if not relative_paths:
        return
    tile_width, tile_height = 330, 275
    board = Image.new("RGB", (tile_width * 3, tile_height * ((len(relative_paths) + 2) // 3)), "white")
    board_draw = ImageDraw.Draw(board)
    for index, relative in enumerate(relative_paths):
        image = dataset.train[relative]
        with Image.open(image.path) as source:
            thumb = source.convert("RGB")
        thumb.thumbnail((tile_width - 20, tile_height - 33))
        draw = ImageDraw.Draw(thumb)
        sx, sy = thumb.width / image.width, thumb.height / image.height
        for box in dataset.boxes[relative]:
            x, y = box.x * sx, box.y * sy
            draw.rectangle((x, y, x + box.width * sx, y + box.height * sy), outline="#39f3c2", width=2)
            label = str(box.category_id)
            text_box = draw.textbbox((x, y), label)
            draw.rectangle(text_box, fill="#102f3f")
            draw.text((x, y), label, fill="white")
        col, row = index % 3, index // 3
        origin_x, origin_y = col * tile_width, row * tile_height
        board.paste(thumb, (origin_x + (tile_width - thumb.width) // 2, origin_y + 8))
        board_draw.text(
            (origin_x + 10, origin_y + tile_height - 20),
            f"{Path(relative).name[:35]} | {len(dataset.boxes[relative])} objects",
            fill="#102f3f",
        )
    output = io.BytesIO()
    board.save(output, format="PNG")
    write_atomic(target, output.getvalue())


def inspect(data_root: Path, run_dir: Path, source_revision: str):
    dataset = load_dataset(data_root)
    objects = Counter()
    images = defaultdict(set)
    for relative, boxes in dataset.boxes.items():
        for box in boxes:
            objects[box.category_id] += 1
            images[box.category_id].add(relative)
    table = io.StringIO(newline="")
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(("category_id", "category_name", "image_count", "object_count"))
    for key in sorted(dataset.categories):
        writer.writerow((key, dataset.categories[key], len(images[key]), objects[key]))
    counts = Counter(len(dataset.boxes.get(relative, [])) for relative in dataset.train)
    write_atomic(run_dir / "class_counts.csv", table.getvalue().encode("utf-8"))
    write_json(run_dir / "dataset_summary.json", {
        "train_images": len(dataset.train),
        "test_images": len(dataset.test),
        "expected_image_counts": {"train": 232, "test": 842},
        "categories_defined": len(dataset.categories),
        "categories_with_valid_objects": len(objects),
        "valid_objects": sum(objects.values()),
        "train_images_by_valid_box_count": dict(counts),
        "issue_counts": dataset.issues,
        "issue_examples": dataset.examples,
    })
    contact_sheet(dataset, run_dir / "bbox_examples.png")
    environment(data_root, run_dir, source_revision)
    print(f"Train images: {len(dataset.train)} | Test images: {len(dataset.test)} | Valid objects: {sum(objects.values())}")
    print(f"Reports: {run_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser)
    parser.add_argument("--source-revision", required=True, help="Git commit for the code being executed")
    args = parser.parse_args()
    inspect(args.data_root, args.run_dir, args.source_revision)
