# 从零手写 Vision Transformer（ViT）· CIFAR-10 图像分类

> 一个以“理解 Transformer 底层数学”为目标的学习型项目：不使用 `nn.Transformer` 和 `nn.MultiheadAttention`，手写 Scaled Dot-Product Attention、Multi-Head Attention、Encoder Block、Patch Embedding 与正弦位置编码，并在 CIFAR-10 上完成四组对照实验。

**最终结果：v2 最佳 Test Accuracy 80.85%（ep42），Test Loss 0.9637。**

> 说明：仓库不包含训练好的模型权重；训练日志保存在 `logs_ViT_train/`，README 中的曲线均由这些 TensorBoard event 文件重绘（未做平滑）。完整结论见 [实验总结.md](实验总结.md)。

![四版本测试准确率对比](assets/accuracy_comparison.png)

## 1. 项目背景

这个项目不是要复现某个 SOTA，而是为了把 Transformer 里的几个关键问题真正算清楚、跑通：

- `QK^T / sqrt(d_k)` 的 shape 怎么流转，Mask 怎么广播；
- 多头注意力里 `view / transpose / contiguous` 为什么必须按这个顺序；
- 残差、LayerNorm、FFN 在 Encoder Block 里各放在什么位置；
- 图像怎么变成 token 序列，`[CLS]` 和位置编码怎么加；
- 一个小 ViT 在 CIFAR-10 上到底能跑到多少，数据增强、`[CLS]`、学习率调度分别有什么影响。

更早的学习过程从 CIFAR-10 自建 CNN 开始，之后用 ResNet18 迁移学习做到 93.23%，再转向手写 Transformer。CNN / ResNet / 位置编码推导等更详细的过程记录在这份对话里：

- [DeepSeek 分享：从 CNN 到手写 Transformer 的学习记录](https://chat.deepseek.com/share/nn5ai5vm095udbpq8k)

本 README 只记录 **ViT 阶段** 的代码、实验和结果。

## 2. 环境

| 项目 | 配置 |
| :--- | :--- |
| 系统 | Windows 11 |
| GPU | RTX 4050 Laptop 6GB |
| CUDA | 12.6 |
| Python | 3.10 |
| PyTorch | 2.8.0+cu126 |
| torchvision | 0.23.0+cu126 |
| TensorBoard | 2.20.0 |

训练 50 个 epoch 大约需要 90 分钟（batch size 256，单卡）。数据集首次运行会自动下载到 `data/`，该目录已被 `.gitignore` 排除。

## 3. 目录结构

```text
transformer-from-scratch/
├── PatchEmbedding.py              # Conv2d(k=4, s=4) 切 patch
├── attention_mask.py              # 手写 Scaled Dot-Product Attention（含 mask）
├── multi_head_attention.py        # 手写多头注意力 + 输出投影
├── transformer_encoder.py         # Post-Norm Encoder Block
├── transformer_classifier.py      # v1：无 CLS，mean pooling
├── transformer_classifier_v3.py   # v3：CLS 在 PE 之前
├── transformer_classifier_v2.py   # v2 / v4：CLS 不参与 PE
├── transformer_classifier_v4.py   # 与 v2 结构相同，用于调度器对照
├── train_vit.py                   # v1 训练脚本
├── train_vit_v3.py                # v3 训练脚本
├── train_vit_v4.py                # v4 训练脚本（激进 StepLR）
├── train_vit_v2.py                # v2 训练脚本（最终版，恒定 LR）
├── logs_ViT_train/                # TensorBoard event 日志（v1-v4）
├── assets/                        # README 曲线图
└── 实验总结.md                     # 更完整的结果分析与反思
```

> 版本编号是迭代编号，不是严格的时间顺序。`v2` 是最终采用版本；`v4` 是学习率调度的对照实验。

## 4. 模型结构

```mermaid
flowchart LR
    A["图像 B×3×32×32"] --> B["PatchEmbedding<br/>Conv2d 4×4, stride 4"]
    B --> C["Patch tokens<br/>B×64×512"]
    C --> D["加正弦位置编码"]
    D --> E["拼接 CLS token<br/>B×65×512"]
    E --> F["6 × Post-Norm Encoder Block"]
    F --> G["LayerNorm + 取 CLS"]
    G --> H["Linear 512→10"]
```

核心组件：

- **Patch Embedding**：`Conv2d(3, 512, kernel_size=4, stride=4)`，把 32×32 图像切成 8×8=64 个 patch，得到 `[B, 64, 512]`。
- **Positional Encoding**：正余弦绝对位置编码，`register_buffer` 注册，不参与梯度更新；`max_len=100`。
- **CLS Token**：可学习参数 `[1, 1, 512]`，按 batch 扩展后拼在 patch 序列前面。
- **Encoder Block**：Post-Norm 结构，6 层；每层包含 8 头自注意力和 `512 → 2048 → 512` 的 ReLU FFN，残差连接与 dropout 0.1。
- **分类头**：最后一层 LayerNorm 后取 CLS（v1 取 64 个 token 的均值），再接 `Linear(512, 10)`。

关键 shape 流：

```text
[B, 3, 32, 32]
  └─ PatchEmbedding ──> [B, 64, 512]
  └─ + Positional Encoding ──> [B, 64, 512]
  └─ cat CLS ──> [B, 65, 512]
  └─ 6 × Encoder Block ──> [B, 65, 512]
  └─ LayerNorm + CLS ──> [B, 512]
  └─ Linear ──> [B, 10]
```

## 5. 数据与训练设置

| 设置 | 值 |
| :--- | :--- |
| 数据集 | CIFAR-10（50k train / 10k test） |
| 训练增强 | `RandomCrop(32, padding=4)` + `RandomHorizontalFlip` |
| 测试预处理 | `ToTensor` + `Normalize((0.5,0.5,0.5), (0.5,0.5,0.5))` |
| Batch size | 256 |
| 优化器 | Adam，`lr=1e-4`，`weight_decay=1e-4` |
| 损失函数 | CrossEntropyLoss，`label_smoothing=0.1` |
| Warmup | 前 5 个 epoch 线性升到 `1e-4` |
| Dropout | 0.1 |
| 模型维度 | `d_model=512`，`num_heads=8`，`num_layers=6`，`d_ff=2048` |

需要特别说明：本项目**没有单独划分验证集**，最佳 checkpoint 是按 Test Loss 选的。因此 80.85% 属于“在测试集上做过模型选择”的结果，严格意义上会略偏乐观。这个问题在“已知限制”里也会再次提到。

## 6. 实验过程

### 6.1 版本演进

1. **v1：先跑通基线**
   - 不使用数据增强，不使用 `[CLS]`，最后对 64 个 patch token 做 mean pooling。
   - 15 个 epoch，最佳 68.15%（ep14）。
   - 训练 loss 持续下降，但 test loss 在 ep14 之后回升，典型过拟合。

2. **v3：加入数据增强和 `[CLS]`**
   - 训练集加入 RandomCrop + HorizontalFlip。
   - 把 `[CLS]` 拼在 patch 序列最前面，再统一加位置编码（CLS 也参与 PE）。
   - 30 个 epoch，最佳 77.42%（ep29），比 v1 提升约 9.3 个百分点。
   - 第 30 轮 test loss 小幅回升到 1.0282，出现早期过拟合迹象。

3. **v4：尝试激进的 StepLR**
   - 结构与 v2 相同：`[CLS]` 不参与位置编码。
   - 每 10 个 epoch 把学习率除以 10；第 15 轮时 LR 已经降到 `1e-5`，之后基本不再有效更新。
   - 50 个 epoch，最佳 75.57%（ep39），明显欠拟合，说明短周期训练中过早衰减学习率不合适。

4. **v2：最终版**
   - 保留数据增强；`[CLS]` 仍然拼在 patch 前，但**先给 patch 加 PE，再拼 CLS**，让 CLS 不携带绝对位置信息。
   - 使用恒定基础学习率，靠 best checkpoint 保留最优结果。
   - 50 个 epoch，最佳 80.85%（ep42），test loss 0.9637，是四个版本中最好的。

### 6.2 结果汇总

| 版本 | 核心变化 | Epochs | 最佳 Accuracy | 最佳 Test Loss | 说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **v1** | 无增强，无 `[CLS]`，mean pooling | 15 | 68.15%（ep14） | 1.2493（ep14） | 过拟合明显 |
| **v3** | 增强 + `[CLS]` 参与 PE | 30 | 77.42%（ep29） | 1.0191（ep29） | 数据增强带来大幅提升 |
| **v4** | 增强 + `[CLS]` 不参与 PE + 激进 StepLR | 50 | 75.57%（ep39） | 1.0699（ep32） | 学习率过早衰减，欠拟合 |
| **v2** | 增强 + `[CLS]` 不参与 PE + 恒定 LR | 50 | **80.85%（ep42）** | **0.9637（ep42）** | 最终版，收敛最好 |

补充：v1 还有一次延长到 30 个 epoch 的运行，最佳准确率停在 68.05%（ep16），最终 test loss 升到 1.4450，进一步说明继续训练只会加重过拟合。

## 7. 各版本 TensorBoard 曲线

下面每张图都直接读取 `logs_ViT_train/` 里的 TensorBoard event 文件重绘，**没有做平滑**；原始日志可以用 `tensorboard --logdir logs_ViT_train` 打开。同一版本可能保留了多个 epoch 快照，本节使用最终快照：`v1/ep15`、`v3/ep30`、`v4/ep50`、`v2/ep50`。

### 7.1 v1 · 基线（15 epochs）

![v1 TensorBoard 曲线](assets/v1_tensorboard.png)

- 最佳 test loss 1.2493、最佳准确率 68.15%，都出现在 ep14。
- 之后 train loss 继续下降，test loss 却开始上升：模型开始记忆训练集，泛化变差。

<details>
<summary>展开：v1 延长到 30 轮的曲线</summary>

![v1 延长到 30 轮](assets/v1_extended_30ep.png)

最佳准确率没有提升（68.05% @ep16），最终 test loss 却升到 1.4450。这个延长实验比 15 轮版本更清楚地展示了过拟合。

</details>

### 7.2 v3 · CLS + 位置编码（30 epochs）

![v3 TensorBoard 曲线](assets/v3_tensorboard.png)

- 数据增强之后，最终准确率明显高于 v1（77.42% vs 68.15%）；不过 v1 只跑了 15 轮，两者轮数并不对齐。
- 最佳 77.42%（ep29），但 ep30 的 test loss 已从 1.0191 回升到 1.0282。
- 这个版本里 `[CLS]` 也参与了位置编码，是后面 v2 要对照的变量。

### 7.3 v4 · 激进 StepLR（50 epochs）

![v4 TensorBoard 曲线](assets/v4_tensorboard.png)

- 学习率在第 5 轮结束 warmup 后，每 10 轮除以 10：
  - ep15：`1e-5`
  - ep25：`1e-6`
  - ep35：`1e-7`
  - ep45 之后：`1e-8` 量级
- 曲线在 ep20 左右就基本走平，最佳准确率只有 75.57%，在采用数据增强的三个版本中最低。
- 这不是模型容量不够，而是学习率过早降到太低，参数几乎不再更新。

### 7.4 v2 · 最终版（50 epochs）

![v2 TensorBoard 曲线](assets/v2_tensorboard.png)

- 恒定学习率下，准确率一直缓慢爬升，ep42 达到最佳 80.85%。
- ep42 之后 test loss 从 0.9637 回升到 0.9826，最后 8 轮出现轻微过拟合。
- 代码只按 test loss 保存 best checkpoint，并没有实现 Early Stopping，训练实际跑满了 50 轮。

### 7.5 四个版本对比

![四版本准确率对比](assets/accuracy_comparison.png)

- v1 只跑到 15 轮，所以曲线在 ep15 截断。
- v3 在 30 轮内达到 77.42%，但后段已经开始回落。
- v4 的曲线最平，说明模型没有充分学习。
- v2 在 50 轮内持续受益于恒定学习率，最终比 v3 高约 3.4 个百分点。

## 8. 关键观察

1. **数据增强对纯 ViT 很重要。**
   CIFAR-10 只有 5 万张训练图，ViT 又缺少卷积的局部性/平移等变先验，不加增强很容易过拟合。v1 → v3 的提升主要来自数据增强，但这一组同时改了 `[CLS]`，所以不能把 9.3 个百分点全部归因于增强。

2. **`[CLS]` 的位置编码处理值得单独对照。**
   v2 和 v3 的唯一结构差异是 PE 与 CLS 的先后顺序：v3 让 CLS 参与 PE，v2 让 CLS 不参与 PE。最终 v2 高约 3.4 个百分点。这个差异只来自单次运行，不能当成普遍规律，但至少在本实验里，把 CLS 当作纯全局聚合器更稳定。

3. **学习率调度不能盲目“卷”。**
   v4 的 StepLR 在 CNN 上也许常见，但在 50 轮的小 ViT 上过早把 LR 降到 `1e-6` 以下，直接导致欠拟合。对这类短周期、从零训练的实验，恒定 LR + 保存 best checkpoint 反而更稳。

4. **最佳准确率和最佳 loss 不一定在同一轮。**
   v4 的最佳 accuracy 在 ep39，最佳 test loss 在 ep32。表格把两个指标分别标注了 epoch，阅读时不要把它们当成同一轮的结果。

5. **Early Stopping 并没有真正实现。**
   代码里只有“按 test loss 保存 best checkpoint”，没有 patience / break。README 和总结里都按实际情况写成“保存最佳 checkpoint”，不再说“被 Early Stopping 拦截”。

## 9. 复现

```bash
# 环境：按自己的 CUDA 版本安装 PyTorch，然后安装其余依赖
pip install torch torchvision tensorboard

# v1：基线（脚本默认 30 轮；复现 README 的 15 轮结果请把 epoch 改为 15）
python train_vit.py

# v3：数据增强 + CLS 参与 PE，30 轮
python train_vit_v3.py

# v4：激进 StepLR，50 轮
python train_vit_v4.py

# v2：最终版，恒定 LR，50 轮
python train_vit_v2.py

# 查看 TensorBoard 日志
tensorboard --logdir logs_ViT_train
```

注意事项：

- 四个训练脚本都把模型保存为 `best_cifar10_ViT.pth`。如果连续运行，后一个版本会覆盖前一个版本的权重；建议每跑完一个版本先手动改名。
- 仓库不包含 `.pth` 权重，需要自己重新训练。
- 训练脚本没有固定随机种子，重复运行会有一定波动；README 中的数字来自仓库里保存的这批日志。
- `data/` 会在第一次运行时自动下载，已被 `.gitignore` 排除。

## 10. 已知限制

- **单次运行，没有多种子均值/方差。** 文中所有百分比都来自一次具体运行，不能直接当作稳定的总体结论。
- **没有验证集。** best checkpoint 按 test loss 选择，测试集同时承担了“选模型”和“报结果”的角色，80.85% 会偏乐观。
- **没有实现 Early Stopping。** 只保存 best checkpoint，训练仍会跑满预设轮数。
- **模型规模和数据规模都较小。** 80.85% 不是 CIFAR-10 上的强结果；作为对照，ResNet18 迁移学习可以达到 93.23%。
- **结构仍是早期的 Post-Norm + ReLU + 绝对位置编码。** 没有使用 Pre-Norm、GELU、RMSNorm、RoPE、RandAugment、MixUp/CutMix 等现代做法。
- **代码存在版本复制。** `transformer_classifier_v2.py` 和 `transformer_classifier_v4.py` 结构相同，保留重复文件是为了对照训练策略，没有做统一配置化重构。
- **权重文件已删除。** 之前四个版本共用同一个输出文件名，v4 覆盖过 v2 的权重；现在仓库只保留日志，不保留 `.pth`。

## 11. 学术诚信与 AI 使用

项目开发过程中使用了 **DeepSeek** 作为辅助学习工具，主要用于：

- 概念答疑（位置编码、广播、反向传播、Mask 等）；
- 辅助定位 shape 错误、数据增强误用、学习率衰减导致欠拟合等工程问题；
- 讨论消融实验的对比维度。

网络结构代码、训练、日志分析和结果整理由本人完成。更完整的声明见 [实验总结.md](实验总结.md) 第五节。

## 12. 参考

- Vaswani et al., *Attention Is All You Need*: [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
- Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*: [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- 从 CNN 到 Transformer 的学习过程记录：[DeepSeek 分享对话](https://chat.deepseek.com/share/nn5ai5vm095udbpq8k)
- 完整实验结论与反思：[实验总结.md](实验总结.md)
