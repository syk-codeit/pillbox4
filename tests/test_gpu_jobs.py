import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image

from pillbox4.cli import arguments, output_dir
from tools.gpu_jobs.stage import stage


class JobTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "weights.pt").write_bytes(b"stub checkpoint")
        (self.root / "class_map.json").write_text("[42]")
        self.photo = self.root / "sample.png"
        Image.new("RGB", (16, 16)).save(self.photo)
        self.args = arguments("predict", [
            "--data-root", str(self.root), "--weights", "weights.pt",
            "--source", str(self.photo), "--name", "single",
        ])

    def test_portable_remote_inputs(self):
        stage("predict", self.args)
        job = self.root / "jobs/single"
        spec = yaml.safe_load((job / "job.yaml").read_text())
        self.assertNotIn(str(self.root), str(spec["command"]))
        self.assertIn("/job/src/predict.py", spec["command"])
        self.assertIn("/job/input/photos", spec["command"])
        self.assertIn("/job/output", spec["command"])
        self.assertEqual((job / "input/model.pt").read_bytes(), b"stub checkpoint")
        self.assertEqual((job / "input/class_map.json").read_text(), "[42]")
        with Image.open(job / "input/photos/sample.png") as image:
            image.load()
            self.assertEqual(image.size, (16, 16))
        self.assertFalse((job / "source/exps").exists())
        with self.assertRaises(FileExistsError):
            stage("predict", self.args)

    def test_fresh_run_required(self):
        output = output_dir(self.args, "fallback")
        self.assertEqual(output, self.root.resolve() / "runs/single")
        (output / "best.pt").touch()
        with self.assertRaises(FileExistsError):
            output_dir(self.args, "fallback")

    def test_fasterrcnn_inference_keeps_model_and_packages_code(self):
        args = arguments("predict", [
            "--model", "fasterrcnn", "--data-root", str(self.root),
            "--weights", "weights.pt", "--source", str(self.photo),
        ])
        stage("predict", args)
        job = self.root / "jobs" / f"fasterrcnn-{self.root.name}-predict"
        command = yaml.safe_load((job / "job.yaml").read_text())["command"]
        self.assertEqual(command[command.index("--model") + 1], "fasterrcnn")
        for name in ("configs/fasterrcnn.yaml", "pillbox4/common/detection.py",
                     "pillbox4/fasterrcnn/inference.py", "pillbox4/yolo26/inference.py"):
            self.assertTrue((job / "source" / name).is_file())
