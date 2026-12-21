"""Offline only. Use trusted original files and independently verified run records."""

import argparse
import hashlib
import io
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import ultralytics

from pillbox4.checkpoint import checkpoint, restore
from pillbox4.dataset import DATASETS, digest, read_json, write_json

COCO = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


@torch.inference_mode()
def convert(source, expected, output, classes, **metadata):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Source digest mismatch: {source}")
    # The original pickle format requires the upstream package in this offline process only.
    obj = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
    model = obj.get("ema") or obj["model"]
    head = model.model[-1]
    if head.nc != len(classes) or head.reg_max != 1 or head.stride.tolist() != [8, 16, 32]:
        raise ValueError(f"Unexpected detection head: {source}")
    if len(classes) != 80 and [int(model.names[i]) for i in range(head.nc)] != classes:
        raise ValueError(f"Class order mismatch: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    model.nc = head.nc
    artifact = checkpoint(model, classes, source_sha256=expected, max_det=head.max_det,
                          names=[str(model.names[i]) for i in range(head.nc)], **metadata)
    torch.save(artifact, output)
    native, ids = restore(output)
    native.eval()
    model.float().eval()
    if ids != classes or len(artifact["state_dict"]) != 708:
        raise ValueError("Incomplete checkpoint")
    restored = native.state_dict()
    for key, value in model.state_dict().items():
        if not torch.equal(value, restored[key]):
            raise ValueError(f"Changed tensor: {key}")
    image = torch.linspace(0, 1, 3 * 320 * 256).view(1, 3, 320, 256)
    for mode in (False, True):
        model.end2end = mode
        prediction = native(image, end2end=mode, max_det=head.max_det)
        torch.testing.assert_close(prediction, model(image)[0], rtol=0, atol=0)
    print(output.name, metadata.get("dataset"), metadata.get("epoch"), "verified", flush=True)
    return dict(sha256=digest(output), source_sha256=expected, nc=head.nc, **metadata)


def main(args):
    if ultralytics.__version__ != "8.4.230":
        raise RuntimeError("Use Ultralytics 8.4.230 for conversion")
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        root = Path(temp) / "pytorch"
        files = {"yolo26n.pt": convert(args.weights, COCO, root / "yolo26n.pt",
                                        list(range(80)), role="pretrained")}
        records = sorted(args.runs.glob("*/verified.json")) if args.runs else []
        if args.runs and not records:
            raise ValueError("No verified checkpoints")
        for path in records:
            job = read_json(path)
            ds, epochs = job["dataset"], job["epoch"]
            if epochs == 1:
                print(f"Skipping one-epoch smoke run: {path.parent.name}")
                continue
            mapping = path.parent / "input/class_map.json"
            if (job["model"] != "n" or job["weights_sha256"] != COCO or epochs not in (50, 100)
                    or digest(mapping) != DATASETS[ds]["sha256"]["class_map.json"]):
                raise ValueError(f"Incompatible run: {path}")
            best = job["selected"]["internal"]
            for role, sha, epoch in (("best", best["sha256"], best["epoch"]),
                                     ("final", job["final_sha256"], epochs)):
                key = f"{ds}/e{epochs}/{role}.pt"
                if key in files:
                    raise ValueError(f"Duplicate output: {key}")
                source = path.parent / f"result/e{epochs}/{role}.pt"
                files[key] = convert(source, sha, root / key, read_json(mapping),
                                     dataset=ds, epochs=epochs, epoch=epoch, role=role,
                                     training=job["train_args"])
        if args.runs and len(files) == 1:
            raise ValueError("No trained checkpoints to convert")
        write_json(root / "manifest.json", files)
        root.rename(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
