"""Stable Diffusion inference and horizontal scroll assembly."""

from pathlib import Path

from PIL import Image


def load_model(models: dict, adapter: Path | None = None, *, training: bool = False):
    import torch
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    local = models.get("local_path")
    source = (
        local if local and Path(local).is_dir() else models["stable_diffusion_v1_5"]
    )
    dtype = torch.float16 if device == "cuda" and not training else torch.float32
    print(f"Loading {source} on {device}")
    pipe = StableDiffusionPipeline.from_pretrained(
        source, torch_dtype=dtype, use_safetensors=True
    )
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    if adapter is not None:
        load_adapter(pipe, adapter)
    return pipe.to(device)


def load_adapter(pipe, adapter: Path) -> None:
    pipe.load_lora_weights(
        str(adapter),
        weight_name="pytorch_lora_weights.safetensors",
        use_safetensors=True,
        local_files_only=True,
    )


def render(pipe, scene: dict, target: Path, *, seed: int, **parameters) -> Image.Image:
    import torch

    # MPS uses a CPU generator. Preserve CUDA's own random stream when available.
    device = "cuda" if pipe.device.type == "cuda" else "cpu"
    result = pipe(
        prompt=scene["prompt"],
        negative_prompt=scene["negative_prompt"],
        generator=torch.Generator(device=device).manual_seed(seed),
        **parameters,
    )
    if result.nsfw_content_detected is not None and result.nsfw_content_detected[0]:
        raise RuntimeError(
            f"Image filtered for {scene['scene_id']}. Try another description or seed."
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    result.images[0].save(target)
    return result.images[0]


def generate_poem_gallery(
    pipe, scenes: list[dict], output: Path, *, seed: int, **settings
) -> None:
    scroll = Image.new(
        "RGB", (settings["width"] * len(scenes), settings["height"]), "white"
    )
    for i, scene in enumerate(scenes):
        path = output / f"{scene['scene_id']}.png"
        print(f"{scene['line']}  →  {path}  (seed {seed + i})")
        image = render(pipe, scene, path, seed=seed + i, **settings)
        scroll.paste(image, (i * settings["width"], 0))
    scroll.save(output / "collage.png")
