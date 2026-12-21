"""Detect pills in a photo or generate the official submission CSV."""

from pillbox4.cli import arguments, output_dir
from pillbox4.dataset import configuration, write_json
from pillbox4.official import prepared_test_records
from pillbox4.predictor import load_model, predict
from pillbox4.submission import validate, write_submission


def main(args):
    csv_mode = args.format == "csv"
    if csv_mode:
        images = prepared_test_records(args.data_root)
        if args.source != (args.data_root / "datasets/test/images").resolve():
            raise ValueError("CSV output requires datasets/test/images")
    path = args.output
    if not path:
        path = output_dir(args, f"{args.weights.parent.name}-predict") / (
            "submission.csv" if csv_mode else "predictions.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    model, classes = load_model(args.weights, model_name=args.model)
    rows, coverage = predict(model, args.source, classes, configuration(args.model)["inference"],
                             args.device, numeric=csv_mode)
    if csv_mode:
        if coverage["missing_ids"]:
            raise ValueError(f"Missing test detections: {coverage['missing_ids']}")
        write_submission(path, rows)
        validate(path, images, classes)
    else:
        write_json(path, dict(coverage=coverage, predictions=rows))
    print(f"{path}: {coverage['prediction_count']} detections in {coverage['image_count']} images")


if __name__ == "__main__":
    main(arguments("predict"))
