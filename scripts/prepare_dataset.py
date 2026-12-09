"""Download and unpack the official Kaggle competition archive."""

import argparse
import subprocess
import sys
from pathlib import Path, PurePosixPath
from stat import S_ISLNK
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from dataset import ARCHIVE_NAME, COMPETITION, layout, roots


def prepare(data_root: Path):
    data_root.mkdir(parents=True, exist_ok=True)
    archive_path = data_root / ARCHIVE_NAME
    target = data_root / "kaggle"
    # Serialize preparation to prevent concurrent writers replacing the official dataset.
    lock = data_root / ".prepare.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Preparation lock exists: {lock}. Check for an active run before removing a stale lock.") from error
    try:
        if target.exists():
            layout(target)
            print(f"Reusing {target}")
        if not archive_path.is_file():
            with TemporaryDirectory(dir=data_root, prefix=".download-") as stage:
                subprocess.run(
                    [sys.executable, "-m", "kaggle.cli", "competitions", "download", COMPETITION, "--path", stage],
                    check=True,
                )
                downloaded = Path(stage) / ARCHIVE_NAME
                with ZipFile(downloaded) as archive:
                    if not archive.infolist():
                        raise ValueError("Kaggle archive is empty")
                downloaded.replace(archive_path)
        if target.exists():
            return
        with TemporaryDirectory(dir=data_root, prefix=".extract-") as stage:
            extracted = Path(stage) / "kaggle"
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
            extracted.rename(target)
        print(f"Prepared {target}")
    finally:
        lock.rmdir()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    roots(parser, run=False)
    try:
        prepare(parser.parse_args().data_root)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
