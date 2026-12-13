"""The public collection and the CPU-only commands must work without weights."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from PIL import Image

from main import main
from src.data_processor import DEFAULT_CONFIG, load_selection
from src.image_generator import generate_poem_gallery
from src.model_analysis import SWEEP
from src.prompt_generator import generate_poem_prompts

ROOT = DEFAULT_CONFIG.parents[1]
SAMPLES = ROOT / "docs/images"


class CollectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.config, self.scenes = load_selection(DEFAULT_CONFIG)

    def run_cli(self, *options):
        with redirect_stdout(io.StringIO()):
            main(["--output", str(self.out), *options])

    def test_prompt_order_and_missing_scene(self):
        poem = self.config["poems"][0]
        poem["prompts"] = dict(reversed(poem["prompts"].items()))
        self.assertEqual(generate_poem_prompts(poem), self.scenes)
        del poem["prompts"]["scene3"]
        with self.assertRaises(ValueError):
            generate_poem_prompts(poem)

    def test_another_poem(self):
        poem = dict(
            self.config["poems"][0],
            id="other",
            title="雪",
            lines=["一场雪"],
            prompts={"scene1": "Snow"},
        )
        self.config["poems"].append(poem)
        path = self.out / "custom.json"
        path.write_text(json.dumps(self.config), encoding="utf-8")
        self.run_cli("--demo", "--config", str(path), "--poem", "other")
        self.assertEqual(
            pd.read_csv(self.out / "prompts.csv")["prompt"].tolist(), ["Snow"]
        )

    @patch("main.load_model", side_effect=AssertionError("Unexpected model download"))
    def test_export_round_trip(self, _):
        self.run_cli("--demo")
        csv = pd.read_csv(self.out / "prompts.csv")
        parquet = pd.read_parquet(self.out / "prompts.parquet")
        pd.testing.assert_frame_equal(csv, parquet, check_dtype=False)
        self.assertEqual(csv["line"].tolist(), [s["line"] for s in self.scenes])

    @patch("main.load_model", side_effect=AssertionError("Unexpected model download"))
    def test_statistics_from_samples(self, _):
        self.run_cli("--analysis", "--input", str(SAMPLES))
        df = pd.read_csv(self.out / "analysis/statistics.csv")
        self.assertEqual(df["brightness"].tolist(), [130.52, 132.98, 119.07, 121.91])
        self.assertEqual(df["contrast"].tolist(), [40.58, 53.60, 60.01, 47.48])
        with Image.open(self.out / "analysis/statistics.png") as chart:
            chart.verify()

    @patch("main.load_model")
    @patch("src.model_analysis.render")
    def test_only_sweep(self, render, _):
        self.run_cli("--compare", "--seed", "0", "--width", "256")
        self.assertEqual(
            [
                (c.kwargs["num_inference_steps"], c.kwargs["guidance_scale"])
                for c in render.call_args_list
            ],
            list(SWEEP),
        )
        self.assertTrue(
            all(
                c.kwargs["seed"] == 0 and c.kwargs["width"] == 256
                for c in render.call_args_list
            )
        )
        self.assertFalse((self.out / "collage.png").exists())
        self.assertFalse((self.out / "analysis").exists())

    @patch("src.image_generator.render")
    def test_scroll_and_seeds(self, render):
        render.return_value = Image.new("RGB", (16, 8))
        generate_poem_gallery(None, self.scenes, self.out, width=16, height=8, seed=0)
        self.assertEqual(
            [call.kwargs["seed"] for call in render.call_args_list], [0, 1, 2, 3]
        )
        with Image.open(self.out / "collage.png") as image:
            self.assertEqual(image.size, (64, 8))

    def test_gallery_matches_config(self):
        data = json.loads((ROOT / "docs/collection.json").read_text(encoding="utf-8"))
        for item, scene in zip(data["scenes"], self.scenes, strict=True):
            self.assertEqual(
                (item["line"], item["prompt"]), (scene["line"], scene["prompt"])
            )
            self.assertEqual(item["image"], f"{scene['scene_id']}.png")
        self.assertEqual(
            [(s["steps"], s["cfg"]) for s in data["settings"]], list(SWEEP)
        )
        for item in data["scenes"] + data["settings"]:
            with Image.open(SAMPLES / item["image"]) as image:
                self.assertEqual(image.size, (512, 512))
                image.verify()
