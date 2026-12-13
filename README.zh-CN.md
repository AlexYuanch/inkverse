# 诗入墨 · InkVerse

[**进入在线画廊**](https://alexyuanch.github.io/inkverse/)　/　[English](README.md)

诗入墨是我们学习扩散模型时做的一次文生图实验。我们为李白《望庐山瀑布》的每句诗手写一段英文提示词，用 [**Stable Diffusion v1.5（SD 1.5）**](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) 预训练基础模型生成四幅水墨画。

我们选取“日照香炉生紫烟”做[四组参数对照](https://alexyuanch.github.io/inkverse/#compare)，固定提示词和随机种子，观察推理步数和引导系数如何影响山脊的轮廓与紫烟的浓淡。

| 日照香炉生紫烟 | 遥看瀑布挂前川 | 飞流直下三千尺 | 疑是银河落九天 |
|:---:|:---:|:---:|:---:|
| [![山间紫烟](docs/images/scene1.png)](docs/images/scene1.png) | [![松间悬瀑](docs/images/scene2.png)](docs/images/scene2.png) | [![绝壁飞流](docs/images/scene3.png)](docs/images/scene3.png) | [![云雾重山](docs/images/scene4.png)](docs/images/scene4.png) |

在画廊中点选诗句、轻扫画面或按左右方向键切换作品。点击画面可以放大，也可以复制对应的提示词、保存 512 × 512 原图。网页直接展示仓库中的成图，浏览时无需下载模型。

## 先用现成的四幅画试跑

推荐 Python 3.12。在终端中运行以下命令。

```sh
git clone https://github.com/AlexYuanch/inkverse.git
cd inkverse
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-base.txt
python main.py --demo
python main.py --analysis --input docs/images
```

`--demo` 将诗句、提示词和 TF-IDF 关键词导出到 `output/prompts.csv` 和 `output/prompts.parquet`。`--analysis` 读取已有图片，把统计表和图表写入 `output/analysis/`。两条命令都可以在没有模型权重的电脑上运行。

在本机预览网页时，运行 `python -m http.server 8000 --bind 127.0.0.1 --directory docs`，打开 [本地画廊](http://127.0.0.1:8000/)。

## 生成自己的画卷

```sh
python -m pip install -r requirements.txt
python main.py --skip-comparison --output output/lushan
python main.py --compare --seed 42 --output output/lushan
```

程序优先读取 `models/stable-diffusion-v1-5/` 下的 Diffusers 模型目录。如果本地没有模型，首次生成时会下载 [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)。权重另行提供，使用条件见模型卡。程序依次检测 CUDA、Apple MPS 和 CPU，使用 DPM-Solver 多步调度器。

- 直接运行 `python main.py` 会生成单幅画和横向拼图 `collage.png`，再统计图像特征并运行参数对照。
- 默认生成参数为 `--steps 30 --guidance 7.5 --seed 42`，从第一句起每句种子加一。设备和依赖版本可能影响生成结果。
- `--compare` 只为首句生成四组固定参数下的图片，保持提示词、随机种子和分辨率相同。
- `--analysis --input output/lushan` 按场景编号读取图片。程序先对每个像素的 RGB 三个通道取平均，再计算全图的均值和标准差，分别表示亮度和对比度。这些数值描述画面的明暗，无法衡量诗意是否传达准确。

想换一首诗，可以复制[配置文件](config/poems_config.json)，给新诗设置唯一的 `id`，在 `lines` 里按顺序写入诗句，再在 `prompts` 中从 `scene1` 开始逐句填写英文画面描述。运行 `python main.py --config my-poems.json --poem my_id --output output/my_id`。模型接收的是你写的画面描述，程序只去掉首尾空白。

## 紫烟的浓淡

[四组参数对照](https://alexyuanch.github.io/inkverse/#compare)都使用“日照香炉生紫烟”的场景提示词和种子 42。比较中间两组，可以观察步数增加时山脊的变化。最后两组固定 50 步，能看出引导系数提高后画面上方的紫色更加浓郁。耗时为 NVIDIA GeForce RTX 4060 Laptop GPU 上的单次记录。

| 推理步数 | 引导系数 | 耗时（秒） | 原图 |
|---:|---:|---:|---|
| 20 | 5.0 | 5.18 | [查看](docs/images/steps-20-cfg-5.png) |
| 30 | 7.5 | 7.62 | [查看](docs/images/scene1.png) |
| 50 | 7.5 | 12.51 | [查看](docs/images/steps-50-cfg-7.5.png) |
| 50 | 10.0 | 12.60 | [查看](docs/images/steps-50-cfg-10.png) |

## 可选的 LoRA 实验

画廊展示基础模型的生成结果。若要尝试微调，请另备与配置中各段提示词匹配的参考图，按顺序命名为 `scene1.png`、`scene2.png` 等。脚本用 VAE 编码图像，只训练 U-Net 注意力投影层中的低秩适配器。可先用 `--inspect` 查看可训练参数量。少量样本容易过拟合。

```sh
python train_lora.py --inspect
python train_lora.py --images references --epochs 1 --output output/lora
python main.py --lora output/lora --skip-comparison --output output/adapted
```

运行 `python -m unittest discover -s tests -v` 可检查提示词、图像统计、命令行模式和画廊数据。安装完整依赖后，还会用随机初始化的小型 CPU 网络做一次离线训练、保存和重载测试。该测试用于验证代码能否跑通，无法证明微调能提升画质。
