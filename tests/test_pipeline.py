"""Exercise inference and LoRA serialization on a tiny random CPU network, offline."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from src.image_generator import load_adapter, render

HAS_MODEL_DEPS = all(
    importlib.util.find_spec(m) for m in ("torch", "transformers", "diffusers", "peft")
)


@unittest.skipUnless(HAS_MODEL_DEPS, "Install requirements.txt to exercise the model")
class PipelineTests(unittest.TestCase):
    def test_train_save_and_reload(self):
        import torch
        from diffusers import (
            AutoencoderKL,
            DPMSolverMultistepScheduler,
            StableDiffusionPipeline,
            UNet2DConditionModel,
        )
        from PIL import Image
        from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

        from train_lora import attach_adapter, train

        torch.set_num_threads(1)
        torch.manual_seed(7)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            vocab = {"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2}
            (root / "vocab.json").write_text(json.dumps(vocab))
            (root / "merges.txt").write_text("#version: 0.2\n")
            tokenizer = CLIPTokenizer(
                str(root / "vocab.json"), str(root / "merges.txt"), model_max_length=8
            )
            encoder = CLIPTextModel(
                CLIPTextConfig(
                    vocab_size=3,
                    hidden_size=16,
                    intermediate_size=32,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    max_position_embeddings=8,
                    bos_token_id=0,
                    eos_token_id=1,
                    pad_token_id=1,
                )
            )
            unet = UNet2DConditionModel(
                sample_size=16,
                block_out_channels=(16, 32),
                layers_per_block=1,
                down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
                up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
                norm_num_groups=4,
                cross_attention_dim=16,
                attention_head_dim=4,
            )
            vae = AutoencoderKL(
                block_out_channels=(16, 32),
                down_block_types=("DownEncoderBlock2D",) * 2,
                up_block_types=("UpDecoderBlock2D",) * 2,
                latent_channels=4,
                norm_num_groups=4,
                sample_size=32,
            )
            pipe = StableDiffusionPipeline(
                vae=vae,
                unet=unet,
                text_encoder=encoder,
                tokenizer=tokenizer,
                scheduler=DPMSolverMultistepScheduler(steps_offset=1),
                safety_checker=None,
                feature_extractor=None,
                requires_safety_checker=False,
            )
            pipe.set_progress_bar_config(disable=True)
            attach_adapter(pipe, 2)
            self.assertTrue(
                all("lora_" in k for k, p in unet.named_parameters() if p.requires_grad)
            )
            ref = root / "ref.png"
            Image.new("RGB", (32, 32), "gray").save(ref)
            train(pipe, [(ref, "a")], root / "adapter", 1, 0.0001, (32, 32))
            self.assertTrue(
                any(
                    "lora_B" in name and p.abs().max().item() > 0
                    for name, p in unet.named_parameters()
                )
            )
            unet.eval()
            pipe.unload_lora_weights()
            load_adapter(pipe, root / "adapter")
            result = render(
                pipe,
                {"scene_id": "scene1", "prompt": "a", "negative_prompt": ""},
                root / "out.png",
                seed=0,
                width=32,
                height=32,
                num_inference_steps=2,
                guidance_scale=2.0,
            )
            self.assertEqual(result.size, (32, 32))
