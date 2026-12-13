"""Report pixel statistics and compare the same prompt at four settings."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

from .image_generator import render

SWEEP = ((20, 5.0), (30, 7.5), (50, 7.5), (50, 10.0))


def save_report(df: pd.DataFrame, label: str, columns: dict, path: Path) -> None:
    from matplotlib.figure import Figure

    fig = Figure(figsize=(5 * len(columns), 3.5), layout="constrained")
    axes = fig.subplots(1, len(columns), squeeze=False)[0]
    for ax, (field, title) in zip(axes, columns.items(), strict=True):
        bars = ax.bar(df[label], df[field], color="#45615b", width=0.65)
        ax.bar_label(bars, padding=4, fontsize=9)
        ax.margins(y=0.18)
        ax.set_title(title, loc="left")
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(axis="x", labelrotation=20, labelsize=9)
    fig.savefig(path, dpi=150)


def analyze_generation(scenes: list[dict], source: Path, output: Path) -> pd.DataFrame:
    rows = []
    for scene in scenes:
        path = source / f"{scene['scene_id']}.png"
        with Image.open(path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
            gray = rgb.mean(axis=2)
            rows.append(
                {
                    "scene": scene["scene_id"],
                    "line": scene["line"],
                    "width": image.width,
                    "height": image.height,
                    "brightness": gray.mean(),
                    "contrast": gray.std(),
                    "mean_channel_std": rgb.std(axis=(0, 1), dtype=np.float64).mean(),
                    "size_kib": path.stat().st_size / 1024,
                }
            )
    df = pd.DataFrame(rows).round(2)
    output.mkdir(parents=True, exist_ok=True)
    df.to_csv(output / "statistics.csv", index=False, encoding="utf-8-sig")
    save_report(
        df,
        "scene",
        {
            "brightness": "Mean intensity (0–255)",
            "contrast": "Intensity standard deviation",
            "size_kib": "PNG size (KiB)",
        },
        output / "statistics.png",
    )
    return df


def run_parameter_sweep(
    pipe, scene: dict, output: Path, *, seed: int, width: int, height: int
) -> pd.DataFrame:
    rows = []
    output.mkdir(parents=True, exist_ok=True)
    for steps, cfg in SWEEP:
        filename = f"steps-{steps}-cfg-{cfg:g}.png"
        start = perf_counter()
        render(
            pipe,
            scene,
            output / filename,
            seed=seed,
            width=width,
            height=height,
            num_inference_steps=steps,
            guidance_scale=cfg,
        )
        rows.append(
            {
                "setting": f"{steps} / {cfg:g}",
                "steps": steps,
                "guidance": cfg,
                "seed": seed,
                "seconds": round(perf_counter() - start, 2),
                "file": filename,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(output / "comparison.csv", index=False)
    save_report(
        df,
        "setting",
        {"seconds": "Seconds per image · steps / guidance"},
        output / "timing.png",
    )
    return df
