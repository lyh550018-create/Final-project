# NumPy 实现 OpenCLIP ViT-B/32 图文双向检索

本仓库是 Python 程序设计期末项目的完成版：不依赖 PyTorch，只用基础 NumPy 实现微调后 OpenCLIP ViT-B/32 的图像塔、文本塔前向推理与对称对比损失，支持「输入文字返回最匹配图片」和「粘贴图片路径返回标题与导语」两个方向的检索。课程给出的 45 个填空（9 组 TODO）全部补齐，数值与课程提供的教师 FP32 参考一致；图像塔的实现思路延续了小项目一。

## 文件说明

- `image_encoder.py`：图像塔。切块（TODO-01）、多头注意力的分头与计算（TODO-02/03）、Transformer 块（TODO-04）、嵌入（TODO-05）、整塔前向与 L2 归一化（TODO-06）
- `text_encoder.py`：文本塔。12 层因果注意力、EOT 池化与投影（TODO-07）
- `clip.py`：余弦相似度矩阵（TODO-08）与对称对比损失（TODO-09），以及排序工具
- `preprocess_image.py`、`preprocess_text.py`：PIL 预处理与原版 BPE 分词（课程提供）
- `test.py`：参考值校验与交互式检索入口（课程提供）
- `demo_data/`：10 组精选图文对、教师参考特征 `reference.npz`、案例清单 `cases.json`，以及课程原重建脚本 `rebuild.py`（其还原流程需 `demo_data/data.csv` 与教师端特征文件，未随学生材料发放，本仓库直接使用已恢复好的演示数据）
- `LAB_README.md`：课程原始实验说明（保留备查）

## 运行方法

环境：Python 3.13（conda 环境 PythonProject），依赖只有 numpy 与 Pillow。

```powershell
pip install numpy pillow
```

课程提供的模型权重 `openclip.npz`（585 MB）体积较大，未随仓库分发；运行前把它放到本目录（与 `test.py` 同级）。随材料发放的两万条记录 `data.csv`（23 MB）只有课程原脚本 `rebuild.py` 会读，本仓库的代码不依赖它，放在根目录备查即可。

```powershell
python test.py --check
python test.py
python test.py --text "a person riding a bicycle"
python test.py --image "C:\path\to\photo.jpg"
```

`--check` 会与教师 FP32 参考逐值比对（rtol=5e-4、atol=5e-5），并跑 10 个精选检索案例；`--full-gallery` 的两万候选模式还需要上级目录的 `datasets/sources.csv` 与教师端的 `openclip_teacher/runs/current/gallery.npz`，仓库不含。

## 实现要点

- 切块用 reshape 把 224 拆成 7×32，transpose 把块的行列轴移到前面后展平成 `[B,49,3072]`，展平顺序与 conv1 权重的 `[C,32,32]` 一致
- 注意力按「头 × 64 维」分块，`softmax(QKᵀ/√64)V`；文本塔传 `causal=True`，checkpoint 没有 padding mask，EOT 之后的 PAD 靠因果掩码隔离
- Transformer 块是 pre-norm 结构：先归一化再做注意力/MLP，两条残差都加在更新后的主干上
- 图像塔取 CLS，文本塔取每行第一个 `EOT=49407` 池化；`visual.proj` 与 `text_projection` 是 `[in,out]` 不转置，其余线性权重是 `[out,in]`，需要转置
- 两塔输出做 L2 归一化，点积即余弦相似度；损失为两个检索方向交叉熵的平均

## 验证结果

`python test.py --check` 全部通过：图像/文本 embedding 与教师 FP32 参考在 rtol=5e-4、atol=5e-5 内一致；对称对比损失 1.292e-05；10 个检索案例 10/10 命中。演示集是课程挑选的成功案例，不代表两万条数据上的整体精度。
