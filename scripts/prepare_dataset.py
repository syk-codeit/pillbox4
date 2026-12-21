"""Download and unpack the official Kaggle competition archive."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from PIL import Image

from dataset import ARCHIVE_NAME, COMPETITION, digest, layout, prepared_test_records, roots, test_records


def prepare_test(data_root: Path, test_dir: Path):
    records = test_records(test_dir)
    if len(records) != 842:
        raise ValueError("Expected 842 official test images")
    target = data_root / "datasets" / "test" / "images"
    if target.exists():
        staged = prepared_test_records(data_root)
        if records.keys() != staged.keys():
            raise ValueError("Prepared test IDs differ from the official test set")
        for key, record in records.items():
            image = staged[key].path
            if not image.samefile(record.path) and digest(image) != digest(record.path):
                raise ValueError(f"Different image already exists: {image}")
        return

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        images = Path(tmp) / "images"
        images.mkdir()
        for key, record in records.items():
            source = record.path.resolve(strict=True)
            output = images / f"{key}.png"
            try:
                os.link(source, output)
            except OSError:
                shutil.copyfile(source, output)
            with Image.open(output) as photo:
                if photo.format != "PNG":
                    raise ValueError(f"Expected PNG: {source}")
                photo.load()
        images.rename(target)


def prepare(data_root: Path):
    target = data_root / "kaggle"
    target.mkdir(parents=True, exist_ok=True)
    archive_path = target / ARCHIVE_NAME
    lock = data_root / ".prepare.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Preparation lock exists: {lock}. Check for an active run before removing a stale lock.") from error
    try:
        if not archive_path.is_file():
            with TemporaryDirectory(dir=target, prefix=".download-") as stage:
                subprocess.run(
                    [sys.executable, "-m", "kaggle.cli", "competitions", "download", COMPETITION, "--path", stage],
                    check=True,
                )
                downloaded = Path(stage) / ARCHIVE_NAME
                with ZipFile(downloaded) as archive:
                    if not archive.infolist():
                        raise ValueError("Kaggle archive is empty")
                downloaded.replace(archive_path)

        if not any(target.rglob("train_images")):
            with TemporaryDirectory(dir=target, prefix=".extract-") as stage:
                extracted = Path(stage)
                with ZipFile(archive_path) as archive:
                    for member in archive.infolist():
                        path = PurePosixPath(member.filename)
                        if (
                            path.is_absolute() or ".." in path.parts or "\\" in member.filename
                            or ":" in member.filename or S_ISLNK(member.external_attr >> 16)
                        ):
                            raise ValueError(f"Invalid archive member: {member.filename}")
                    archive.extractall(extracted)
                layout(extracted)
                children = list(extracted.iterdir())
                if any((target / child.name).exists() for child in children):
                    raise ValueError("Refusing to overwrite existing Kaggle files")
                for child in children:
                    child.rename(target / child.name)
        _, test, _ = layout(target)
        prepare_test(data_root, test)
        print(f"Prepared {target} and {data_root / 'datasets/test/images'}")
    finally:
        lock.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser, run=False)
    try:
        prepare(parser.parse_args().data_root)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
