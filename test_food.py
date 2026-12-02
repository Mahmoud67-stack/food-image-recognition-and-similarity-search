import argparse
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from food import backbone, evaluate, predict, subset, train, train_head
from PIL import Image


class FixtureFood:
    classes = ("red", "green")

    def __init__(self, root, split, transform, download):
        self.transform = transform
        self.labels = [0, 1, 0, 1]
        folder = root / split
        folder.mkdir(parents=True)
        self._image_files = []
        for i, label in enumerate(self.labels):
            path = folder / f"{i}.png"
            Image.new("RGB", (240, 240), ("red", "green")[label]).save(path)
            self._image_files.append(path)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        with Image.open(self._image_files[index]) as image:
            return self.transform(image.convert("RGB")), self.labels[index]


class FoodTests(unittest.TestCase):
    def test_train_and_predict_round_trip_with_generated_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with (
                patch("food.Food101", FixtureFood),
                patch("food.backbone", side_effect=lambda pretrained: backbone(False)),
                redirect_stdout(io.StringIO()),
            ):
                train(
                    argparse.Namespace(
                        data=root / "data",
                        output=root / "result",
                        train_limit=0,
                        test_limit=0,
                        seed=42,
                        epochs=1,
                    )
                )
            report = json.loads((root / "result" / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["gallery_images"], 4)
            self.assertEqual(report["test_images"], 4)
            with redirect_stdout(io.StringIO()) as out:
                predict(
                    argparse.Namespace(
                        model=root / "result" / "food.pt",
                        image=root / "data" / "test" / "0.png",
                        k=2,
                    )
                )
            result = json.loads(out.getvalue())
            self.assertEqual(len(result["neighbors"]), 2)
            self.assertTrue(all(item["image"].startswith("train/") for item in result["neighbors"]))

    def test_model_shapes_and_deterministic_sampling(self):
        torch.set_num_threads(1)
        with torch.no_grad():
            output = backbone(pretrained=False)(torch.rand(2, 3, 224, 224))
        self.assertEqual(tuple(output.shape), (2, 576))
        self.assertEqual(list(subset(list(range(40)), 5, 42)), list(subset(list(range(40)), 5, 42)))

    def test_heldout_retrieval_report(self):
        train = torch.tensor([[1.0, 0.1], [1.0, 0.2], [0.1, 1.0], [0.2, 1.0]])
        labels = torch.tensor([0, 0, 1, 1])
        head = train_head(train, labels, 2, epochs=2)
        test = torch.tensor([[1.0, 0.05], [0.05, 1.0]])
        report = evaluate(head, test, torch.tensor([0, 1]), train, labels, ["a", "b"])
        self.assertEqual(report["test_images"], 2)
        self.assertEqual(report["same_class_hit_rate_at_5"], 1)
