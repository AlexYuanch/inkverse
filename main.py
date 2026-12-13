"""Run InkVerse from the command line."""

import argparse
import math
from pathlib import Path

from src.data_processor import DEFAULT_CONFIG, export_dataset, load_selection
from src.image_generator import generate_poem_gallery, load_model
from src.model_analysis import analyze_generation, run_parameter_sweep


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="InkVerse · render a poem as a sequence of ink landscapes."
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Export prompts only, without model weights.",
    )
    mode.add_argument(
        "--analysis",
        "--skip-generation",
        action="store_true",
        help="Analyze existing scene PNGs only.",
    )
    mode.add_argument(
        "--compare",
        action="store_true",
        help="Only render the four settings for the first line.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="PNG directory for --analysis (defaults to --output).",
    )
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--poem", help="Poem ID. Defaults to the first poem in the collection."
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--width", type=int)
    parser.add_argument("--height", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance", type=float)
    parser.add_argument("--lora", type=Path, help="Local Diffusers LoRA directory.")
    parser.add_argument("--skip-comparison", action="store_true")
    parser.add_argument("--skip-analysis", action="store_true")
    args = parser.parse_args(argv)
    if args.input and not args.analysis:
        parser.error("--input requires --analysis.")
    if args.compare and (
        args.steps is not None or args.guidance is not None or args.skip_comparison
    ):
        parser.error("--compare uses four fixed step and guidance pairs.")
    if args.analysis and args.skip_analysis:
        parser.error("--analysis and --skip-analysis conflict.")

    try:
        config, scenes = load_selection(args.config, args.poem)
        out = args.output
        if args.analysis:
            print(
                analyze_generation(
                    scenes, args.input or out, out / "analysis"
                ).to_string(index=False)
            )
            return
        if args.demo:
            export_dataset(scenes, out)
            return

        defaults = config["generation"]
        shared = {
            key: getattr(args, key) if getattr(args, key) is not None else defaults[key]
            for key in ("seed", "width", "height")
        }
        steps = (
            args.steps if args.steps is not None else defaults["num_inference_steps"]
        )
        guidance = (
            args.guidance if args.guidance is not None else defaults["guidance_scale"]
        )
        if any(shared[k] < 8 or shared[k] % 8 for k in ("width", "height")):
            parser.error("Width and height must be positive multiples of 8.")
        if steps < 1 or guidance < 0 or not math.isfinite(guidance):
            parser.error(
                "Steps must be positive and guidance must be finite and non-negative."
            )
        if args.lora and not args.lora.is_dir():
            parser.error(f"Missing LoRA directory: {args.lora}")
        export_dataset(scenes, out)
        pipe = load_model(config["models"], args.lora)
        if not args.compare:
            generate_poem_gallery(
                pipe,
                scenes,
                out,
                **shared,
                num_inference_steps=steps,
                guidance_scale=guidance,
            )
            if not args.skip_analysis:
                print(
                    analyze_generation(scenes, out, out / "analysis").to_string(
                        index=False
                    )
                )
        if not args.skip_comparison:
            print(
                run_parameter_sweep(
                    pipe, scenes[0], out / "comparison", **shared
                ).to_string(index=False)
            )
    except (OSError, ValueError, KeyError, ModuleNotFoundError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
