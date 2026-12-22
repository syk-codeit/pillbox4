"""Train a detector on a reviewed PillBox4 dataset."""

from pillbox4.cli import arguments, output_dir
from pillbox4.dataset import configuration


def main(args):
    if args.model == "fasterrcnn":
        from pillbox4.fasterrcnn.trainer import train
    else:
        from pillbox4.yolo26.trainer import train

    train(args, configuration(args.model), output_dir(args, f"{args.dataset}-e{args.epochs}"))


if __name__ == "__main__":
    main(arguments("train"))
