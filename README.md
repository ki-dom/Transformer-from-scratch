# Transformer from Scratch · 中译英

用 PyTorch 从零实现 [Transformer](https://arxiv.org/abs/1706.03762)，训练一个中文到英文的翻译模型。核心架构见 [model.py](model.py)，推理支持 [Greedy Search 和 Beam Search](decode.py)。

## 数据集

本项目使用了 Hugging Face 上 [WMT17 中英平行语料（zh-en）](https://huggingface.co/datasets/wmt/wmt17/tree/main/zh-en) 的部分数据。

每个划分都保留中英文各自不超过 150 个字符的句对，并去除完全重复的句对。处理后的数据位于 [dataset/processed](dataset/processed)，中英文分别使用 8,000 和 16,000 词表大小的 BPE 分词器。

| 训练集 | 验证集 | 测试集 |
|---:|---:|---:|
| 912,768 句对 | 975 句对 | 1,144 句对 |

## 快速开始

在 Linux 上安装 [Git LFS](https://git-lfs.com/) 和 Conda 后，下载代码、数据和模型权重，然后使用 [environment.yaml](environment.yaml) 创建环境。

```bash
git lfs install
git clone https://github.com/ki-dom/Transformer-from-scratch.git
cd Transformer-from-scratch
git lfs pull

conda env create -f environment.yaml
conda activate learn
```

### 训练（可选）

在 [config.py](config.py) 中设置 `device`。默认值为 `cuda:3`，单卡环境请改为 `cuda:0`。

```bash
python train.py
```

模型权重、日志、验证译文和训练曲线保存在 `runs/<实验时间>/` 下。

### 翻译与测试

仓库已通过 Git LFS 提供训练好的模型权重，默认加载第 10 轮的 `model_epoch_9.pt`。在 [config.py](config.py) 中设置好 `device` 后，即可直接翻译或测试，无需重新训练。

`decode_method` 默认为 `"greedy"`，改为 `"beam_search"` 即可启用束搜索。

```bash
python infer.py  # 交互式翻译
python test.py   # 在测试集上计算 SacreBLEU
```

## 实验结果

模型约有 5,200 万个参数，编码器和解码器各 6 层。训练 10 轮后，使用贪心解码，在上述处理后的验证集和测试集上分别取得 **11.17** 和 **10.40** 的 SacreBLEU 分数。

| 中文输入 | 模型译文 |
|---|---|
| 我喜欢读书 | I like to read |
| 他还欢迎更多中国人来乌干达投资和旅游。 | He also welcomed the increased Chinese investment and tourism in Uganda . |
