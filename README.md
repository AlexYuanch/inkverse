# InkVerse · 诗入墨

[**Open the gallery · 在线画廊**](https://alexyuanch.github.io/inkverse/)　/　[中文说明](README.zh-CN.md)

We built InkVerse to learn how diffusion models turn text into images. We wrote an English prompt for each line of Li Bai’s *Watching the Waterfall at Mount Lu* and used the pretrained [**Stable Diffusion v1.5 (SD 1.5)**](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) base model to generate four ink landscapes.

For the opening line, we kept the prompt and random seed fixed to explore how denoising steps and guidance scale affect the mountain ridge and the violet mist. [Compare the four settings](https://alexyuanch.github.io/inkverse/#compare).

| 日照香炉生紫烟 | 遥看瀑布挂前川 | 飞流直下三千尺 | 疑是银河落九天 |
|:---:|:---:|:---:|:---:|
| [![Violet mist](docs/images/scene1.png)](docs/images/scene1.png) | [![Pines around a waterfall](docs/images/scene2.png)](docs/images/scene2.png) | [![A waterfall between cliffs](docs/images/scene3.png)](docs/images/scene3.png) | [![Ridges in mist](docs/images/scene4.png)](docs/images/scene4.png) |

Select a line in the gallery to read its translation, copy the prompt, or save the 512 × 512 PNG. Use the arrow keys or swipe to move through the paintings. The gallery displays the included images and runs entirely in the browser.

## Try it without model weights

Use Python 3.12 from the repository root. The first command exports the poem, prompts and TF-IDF keywords as CSV and Parquet. The second measures the four included images and writes a chart and CSV to `output/analysis/`.

```sh
git clone https://github.com/AlexYuanch/inkverse.git
cd inkverse
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-base.txt
python main.py --demo
python main.py --analysis --input docs/images
```

For a local gallery, run `python -m http.server 8000 --bind 127.0.0.1 --directory docs` and open [localhost:8000](http://127.0.0.1:8000/).

## Render a poem

```sh
python -m pip install -r requirements.txt
python main.py --skip-comparison --output output/lushan
python main.py --compare --seed 42 --output output/lushan
```

The first render uses a local Diffusers directory at `models/stable-diffusion-v1-5/` when present. Otherwise it downloads the [SD 1.5 checkpoint](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5). Check the model card for its terms. Weights are separate from this repository. The pipeline chooses CUDA, Apple MPS or CPU and uses the DPM-Solver multistep scheduler.

- `python main.py` renders the individual scenes and `collage.png`, computes statistics and runs the four comparisons.
- `--steps 30 --guidance 7.5 --seed 42` are the gallery generation defaults. Each successive line increments the seed by one. Exact pixels can vary across devices and library versions.
- `--compare` renders just the first line at the four fixed step and guidance pairs. It holds the prompt, seed and resolution constant.
- `--analysis --input output/lushan` reads `scene1.png` through `scene4.png`. Brightness and contrast are the mean and standard deviation of the per-pixel RGB average. These measurements describe tone. They do not score how faithfully a painting represents the poem.

To illustrate a different poem, copy [the configuration](config/poems_config.json). Give it a unique `id`, set `lines` in reading order and write one English prompt per line in `prompts`, starting at `scene1`. Run `python main.py --config my-poems.json --poem my_id --output output/my_id`. You control the interpretation of the text. The prompts go to the model exactly as written after trimming surrounding whitespace.

## What changes the mist?

The [four studies](https://alexyuanch.github.io/inkverse/#compare) use the opening line and seed 42. Compare the middle rows for the effect of the step count. The last two hold the step count at 50 and show a stronger violet band as guidance increases. Each time is a single recorded run on an NVIDIA GeForce RTX 4060 Laptop GPU.

| Steps | Guidance | Seconds | Image |
|---:|---:|---:|---|
| 20 | 5.0 | 5.18 | [View](docs/images/steps-20-cfg-5.png) |
| 30 | 7.5 | 7.62 | [View](docs/images/scene1.png) |
| 50 | 7.5 | 12.51 | [View](docs/images/steps-50-cfg-7.5.png) |
| 50 | 10.0 | 12.60 | [View](docs/images/steps-50-cfg-10.png) |

## Optional LoRA experiment

The gallery uses the base model. To try fine-tuning, provide your own reference PNGs named `scene1.png`, `scene2.png` and so on, paired with the descriptions in your configuration. The script encodes images through the VAE and trains only low-rank adapters in the U-Net attention projections. Start with `--inspect` to count trainable parameters. A small set of paired images can overfit quickly.

```sh
python train_lora.py --inspect
python train_lora.py --images references --epochs 1 --output output/lora
python main.py --lora output/lora --skip-comparison --output output/adapted
```

Run `python -m unittest discover -s tests -v` to check the data, images, CLI modes and gallery metadata. With the full dependencies installed, an additional offline test trains and reloads an adapter on a tiny randomly initialized CPU network. It checks the code path only.
