"""One argument contract for direct execution and GPU job preparation."""

import argparse
from pathlib import Path

from .dataset import DATASETS, DEFAULT_ROOT, configuration


def arguments(action, argv=None):
    defaults = configuration()["training"]
    parser = argparse.ArgumentParser(prog=action)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--device", default=str(defaults["device"]))
    parser.add_argument("--name")
    parser.add_argument("--output-dir", type=Path)
    if action in ("train", "evaluate"):
        parser.add_argument("--dataset", choices=DATASETS, default="min80", required=action == "evaluate")
    if action == "train":
        parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    else:
        parser.add_argument("--weights", type=Path, required=True)
    if action == "predict":
        parser.add_argument("--source", type=Path, default=Path("datasets/test/images"))
        parser.add_argument("--format", choices=("csv", "json"), default="json")
        parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.name and (Path(args.name).name != args.name or args.name == ".."):
        parser.error("Use a single directory name")
    if action == "train" and (args.epochs < 1 or args.device == "cpu"):
        parser.error("Training requires a GPU and a positive epoch count")
    args.data_root = args.data_root.expanduser().resolve()
    if action != "train":
        args.weights = (args.data_root / args.weights.expanduser()).resolve(strict=True)
    if action == "predict":
        source = args.source.expanduser()
        if not source.is_absolute() and source.parts[:1] in (("datasets",), ("runs",)):
            source = args.data_root / source
        args.source = source.resolve(strict=True)
    return args


def output_dir(args, name):
    output = (args.output_dir or args.data_root / "runs" / (args.name or name)).resolve()
    output.mkdir(exist_ok=True, parents=True)
    if any(output.iterdir()):
        raise FileExistsError(f"Use a fresh output directory: {output}")
    return output
