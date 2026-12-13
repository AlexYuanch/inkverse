"""Optional LoRA fine-tuning for the SD 1.5 U-Net using image and caption pairs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from diffusers import DDPMScheduler, StableDiffusionPipeline
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig, get_peft_model_state_dict
from PIL import Image, ImageOps

from src.data_processor import DEFAULT_CONFIG, load_selection
from src.image_generator import load_model


def attach_adapter(pipe, rank: int) -> None:
    for model in (pipe.vae, pipe.text_encoder, pipe.unet):
        model.requires_grad_(False)
        model.eval()
    pipe.unet.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=rank,
            init_lora_weights="gaussian",
            target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        )
    )
    total = sum(p.numel() for p in pipe.unet.parameters())
    trainable = sum(p.numel() for p in pipe.unet.parameters() if p.requires_grad)
    print(
        f"U-Net · {trainable:,} trainable / {total:,} parameters ({100 * trainable / total:.3f}%)"
    )


def train(
    pipe,
    pairs: list[tuple[Path, str]],
    output: Path,
    epochs: int,
    lr: float,
    size: tuple[int, int],
) -> None:
    scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
    if scheduler.config.prediction_type != "epsilon":
        raise ValueError("This training loop expects SD 1.5 noise prediction.")
    device = pipe.device
    pipe.unet.train()
    optimizer = torch.optim.AdamW(
        (p for p in pipe.unet.parameters() if p.requires_grad), lr=lr
    )
    for epoch in range(epochs):
        losses = []
        for i in torch.randperm(len(pairs)).tolist():
            path, caption = pairs[i]
            with Image.open(path) as image:
                rgb = ImageOps.fit(
                    image.convert("RGB"), size, method=Image.Resampling.LANCZOS
                )
                pixels = torch.from_numpy(np.array(rgb, dtype=np.float32)).permute(
                    2, 0, 1
                )[None]
            with torch.no_grad():
                latent = pipe.vae.encode(
                    pixels.to(device) / 127.5 - 1
                ).latent_dist.sample()
                latent *= pipe.vae.config.scaling_factor
                tokens = pipe.tokenizer(
                    caption,
                    padding="max_length",
                    truncation=True,
                    max_length=pipe.tokenizer.model_max_length,
                    return_tensors="pt",
                )
                hidden = pipe.text_encoder(tokens.input_ids.to(device))[0]
            t = torch.randint(scheduler.config.num_train_timesteps, (1,), device=device)
            noise = torch.randn_like(latent)
            noisy = scheduler.add_noise(latent, noise, t)
            optimizer.zero_grad(set_to_none=True)
            estimate = pipe.unet(noisy, t, encoder_hidden_states=hidden).sample
            loss = torch.nn.functional.mse_loss(estimate.float(), noise.float())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss for {path.name}")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        print(f"Epoch {epoch + 1}/{epochs} · mean noise MSE {np.mean(losses):.5f}")
    weights = convert_state_dict_to_diffusers(get_peft_model_state_dict(pipe.unet))
    StableDiffusionPipeline.save_lora_weights(
        str(output), unet_lora_layers=weights, safe_serialization=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--images",
        type=Path,
        help="Folder of paired reference images named scene1.png, scene2.png, …",
    )
    mode.add_argument(
        "--inspect",
        action="store_true",
        help="Count trainable parameters without training.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--poem")
    parser.add_argument("--output", type=Path, default=Path("output/lora"))
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    args = parser.parse_args()
    if min(args.rank, args.epochs) < 1 or not 0 < args.lr < float("inf"):
        parser.error("Rank, epochs and learning rate must be positive.")
    config, scenes = load_selection(args.config, args.poem)
    settings = config["generation"]
    if args.images:
        pairs = [
            (args.images / f"{row['scene_id']}.png", row["prompt"]) for row in scenes
        ]
        for path, _ in pairs:
            if not path.is_file():
                parser.error(f"Missing training image: {path}")
    torch.manual_seed(settings["seed"])
    pipe = load_model(config["models"], training=True)
    attach_adapter(pipe, args.rank)
    if args.images:
        train(
            pipe,
            pairs,
            args.output,
            args.epochs,
            args.lr,
            (settings["width"], settings["height"]),
        )


if __name__ == "__main__":
    main()
