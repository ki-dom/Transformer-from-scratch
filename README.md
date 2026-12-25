# Transformer from Scratch · 中译英

用 PyTorch 从随机初始化开始训练一个中文到英文的翻译模型。项目在 [model.py](model.py) 中手写了多头注意力、正弦位置编码、前馈网络、层归一化和 Encoder–Decoder，配套提供 BPE 分词、训练、断点续训、测试和命令行翻译。

**52.00M 参数 · 912,768 条训练句对 · 测试集 SacreBLEU 10.40**

适合想从代码理解 Transformer 的读者。你可以跟着一个句对观察训练时的标签如何错位，再看推理时模型如何从一个 `[SOS]` 逐步生成英文。

[快速开始](#快速开始) · [实现导读](#实现导读) · [数据与分词](#数据与分词) · [实验结果](#实验结果)

## 翻译示例

以下是第 10 轮模型使用贪心解码的实际输出，保留了分词器还原出的空格。

| 中文输入 | 英文输出 |
|---|---|
| 我爱你 | I love you |
| 我喜欢读书 | I like to read |
| 他还欢迎更多中国人来乌干达投资和旅游。 | He also welcomed the increased Chinese investment and tourism in Uganda . |

第三句展示了模型的局限。它保留了地名和话题，但改变了时态，也没有准确表达“更多中国人”这一主体。评估时建议同时检查译文中的数字、专有名词和漏译。

## 快速开始

> 仓库包含处理后的数据和中英文分词器。训练产物位于本地 `runs/`，仓库不含预训练权重。首次使用请先训练模型，或准备与当前配置和分词器匹配的检查点。

### 1. 获取代码和数据

先安装 [Git LFS](https://git-lfs.com/)，然后执行以下命令。后续命令都在项目根目录运行。

```bash
git lfs install
git clone https://github.com/ki-dom/Transformer-from-scratch.git
cd Transformer-from-scratch
git lfs pull
git lfs ls-files
```

最后一条命令应列出 `dataset/processed/` 下的三个 Parquet 文件。如果读取时提示缺少 Parquet 文件头或文件尾，先检查是否只下载了 LFS 指针文件。

### 2. 安装依赖

推荐使用 Linux 和 Python 3.11。下面是独立环境的最小安装示例。GPU 用户请根据驱动和平台选择 [PyTorch 安装命令](https://pytorch.org/get-started/locally/)，替换其中的 `torch` 安装步骤。

```bash
conda create -n transformer-zh-en python=3.11 pip -y
conda activate transformer-zh-en
python -m pip install torch
python -m pip install datasets tokenizers pyarrow matplotlib sacrebleu
python -c "import train, test, infer; print('Imports OK')"
```

[environment.yaml](environment.yaml) 记录了开发环境的完整版本，包含 Linux 专用依赖、CUDA 12.6 版 PyTorch 和本机安装路径。跨机器安装时优先使用上面的最小依赖。交互脚本使用 `readline`，Windows 用户建议在 WSL 中运行。

### 3. 训练

在 [config.py](config.py) 中设置设备。当前默认值为 `cuda:3`，只有一张可见 GPU 时改成 `cuda:0`。也可以使用 `cpu` 检查流程。

```python
"device": "cuda:0",
"resume_path": None,
```

```bash
python train.py
```

每次运行都会创建一个时间戳目录。训练每 10 步记录一次 Loss 和学习率，每轮保存一次检查点，随后对验证集逐句解码并更新 BLEU 曲线。

```text
runs/<实验时间>/
├── checkpoint/
│   ├── model_epoch_0.pt
│   └── ...
├── figures/
│   ├── train_loss.png
│   ├── learning_rate.png
│   └── bleu.png
├── logs.log
└── valid_results.txt
```

**断点续训**时，将 `resume_path` 指向已有的 `.pt` 文件，再执行 `python train.py`。脚本恢复模型、Adam、学习率调度器和全局步数，从下一轮开始。 `num_epochs` 表示目标总轮数。续训会创建新的实验目录，曲线只记录本次运行的数据。

### 4. 交互翻译与测试

先根据验证集表现选择检查点。在 [config.py](config.py) 中将 `test_checkpoint_path` 改为本机实际路径。`infer.py` 和 `test.py` 共用这个配置项。

```python
"test_checkpoint_path": "./runs/<实验时间>/checkpoint/model_epoch_9.pt",
```

文件名从 0 开始编号，`model_epoch_9.pt` 对应第 10 轮。请用实际目录名替换 `<实验时间>`。

**交互翻译**只加载一次模型，输入 `exit` 或 `quit` 退出。

```bash
python infer.py
```

```text
Source: 我喜欢读书
Predicted: I like to read
```

**测试集评估**使用整个测试集计算一次语料级 SacreBLEU。

```bash
python test.py
```

逐句译文和分数写入对应实验目录的 `test_results.txt`。同一目录再次测试会覆盖该文件。建议先在验证集上选定模型，最后再运行测试。

## 实现导读

以“我喜欢读书”为例，假设英文目标按单词切分为 `I like to read`。为突出标签对齐方式，下面省略了 BPE 细节和 Padding。

```text
Encoder 输入    [SOS]  我  喜欢  读书  [EOS]

Decoder 输入    [SOS]    I    like    to    read
预测目标          I     like   to    read   [EOS]
```

训练时，Decoder 在每个位置预测下一个 token。因果掩码阻止它查看未来的词。推理时没有参考译文，Decoder 从 `[SOS]` 开始，每步选择概率最高的 token，直到生成 `[EOS]` 或达到长度上限。

| 建议阅读顺序 | 关注的问题 |
|---|---|
| 1. [dataset.py](dataset.py) | 如何构造错位标签、Padding Mask 和 Causal Mask？ |
| 2. [model.py](model.py) | 如何拆分注意力头？Cross Attention 的 Q、K、V 分别来自哪里？ |
| 3. [train.py](train.py) | 如何忽略 PAD 计算交叉熵、调度学习率、保存权重和验证译文？ |
| 4. [decode.py](decode.py) | 如何复用 Encoder 输出，逐步生成英文？ |
| 5. [infer.py](infer.py) 与 [test.py](test.py) | 单句翻译和整套测试如何复用同一套解码逻辑？ |

## 数据与分词

[dataset/processed/](dataset/processed/) 中每条记录有一个 `translation` 字段。格式示例：

```json
{"translation": {"zh": "我喜欢读书", "en": "I like to read"}}
```

| 文件 | 句对数 | 用途 |
|---|---:|---|
| `train.parquet` | 912,768 | 训练分词器和模型 |
| `valid.parquet` | 975 | 每轮验证与检查点选择 |
| `test.parquet` | 1,144 | 最终评估 |

本次实验保留中英文各自不超过 **150 个字符** 的句对，在各划分内删除中英文均相同的重复记录。仓库提供处理后的文件，原始数据和预处理脚本未纳入当前版本。

模型的 `max_len=112` 按 **BPE token** 计数。中文输入要为 `[SOS]` 和 `[EOS]` 留两个位置，英文输入和标签各留一个位置。更换语料或分词器后，请重新检查长度，超长样本会触发 `max_len is too short`。

- [中文分词器](tokenizer_files/tokenizer_zh.json) 和 [英文分词器](tokenizer_files/tokenizer_en.json) 分别使用 8,000 和 16,000 个词表项。英文 BPE 用 `</w>` 标记词尾。
- `train.py` 优先加载已有 JSON，缺失时才用训练集训练对应的分词器。尝试新词表时，建议将 `tokenizer_path` 指向新目录。
- **保留每次实验的配置和分词器。** 检查点不包含这两份 JSON。即使词表大小相同，token ID 映射发生变化也会影响翻译结果。

## 实验结果

下面记录一次本地训练的第 10 轮结果。模型共有 **52,004,480** 个可训练参数，未使用预训练翻译权重。

| 配置 | 取值 |
|---|---|
| Encoder / Decoder | 各 6 层，Pre-LN，正弦位置编码 |
| 隐藏维度 / 注意力头 / FFN 维度 | 512 / 4 / 1024 |
| Dropout / Batch Size | 0.1 / 32 |
| 优化器 / 训练轮数 / 随机种子 | Adam / 10 / 42 |
| 学习率 | 前 5% 步数从 1e-6 线性预热至 1e-4，随后余弦衰减至 0 |
| 解码 | Greedy Search，每次一条，最大长度 112 |

| 评估集 | 句对数 | SacreBLEU ↑ |
|---|---:|---:|
| Validation | 975 | 11.17 |
| Test | 1,144 | 10.40 |

使用 [SacreBLEU](https://github.com/mjpost/sacrebleu) 2.6.0，英文目标端采用 `13a` 分词，区分大小写，每句一条参考译文，按语料计算，满分 100。以上分数只对应仓库中的处理后划分。比较模型时请固定评估样本、分词方式和解码策略。

## 参与项目

欢迎通过 [Issues](https://github.com/ki-dom/Transformer-from-scratch/issues) 反馈翻译错误或提交复现结果。报告翻译问题时，请附上中文输入、模型输出、参考译文和检查点对应的配置。

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · Transformer 架构
- [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/) · BPE 子词建模
- [A Call for Clarity in Reporting BLEU Scores](https://aclanthology.org/W18-6319/) · BLEU 评估与复现
