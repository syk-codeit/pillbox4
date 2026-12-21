"""Evaluate one PillBox4 checkpoint on a reviewed validation split."""

from pillbox4.cli import arguments, output_dir
from pillbox4.dataset import configuration, load_dataset, write_json


def main(args):
    from pillbox4.metrics import evaluate

    folder, classes, reference = load_dataset(args.data_root, args.dataset)
    output = output_dir(args, f"{args.dataset}-{args.weights.stem}-eval")
    score, rows = evaluate(args.weights, folder, reference, configuration(), args.device)
    write_json(output / "metrics.json", score)
    write_json(output / "predictions.json", rows)
    print(f"{args.dataset} mAP@0.75:0.95 = {score['map']:.8f}")
    return score


if __name__ == "__main__":
    main(arguments("evaluate"))
