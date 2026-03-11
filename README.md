# VinDr-Mammo 乳腺癌 BI-RADS 评级多分类检测系统

## 1. 项目简介

本项目基于医学影像开源数据集 [VinDr-Mammo](https://vindr.ai/datasets/mammo)，构建了一个端到端的乳腺癌 BI-RADS (Breast Imaging-Reporting and Data System) 评级分类流水线。项目旨在通过计算机视觉技术，辅助分析 2D 乳腺钼靶图像，并输出 1 至 5 类的风险评级。

在极度不平衡的医疗数据和有限的本地计算资源下，本项目成功跑通了完整的工程链路，并在轻量级视觉架构上验证了多分类特征提取的可行性。

## 2. 核心架构与工程管线 (Pipeline)

本系统采用解耦的两阶段架构，将物理预处理与医学分类任务分离。你可以点击下方链接查看对应的核心代码实现：

### 阶段一：ROI 提取与物理去噪 (YOLOv11)

* **核心代码**：[`yolo/data_process.py`](./yolo/data_process.py)
* **工程逻辑**：原始钼靶图像包含大量无意义的黑色背景和设备边缘伪影。本项目使用预训练的 YOLOv11 目标检测模型，自动框选并裁剪出包含乳腺组织的核心感兴趣区域（ROI），完成物理层面的图像对齐与背景剔除，极大降低了后续分类网络的算力浪费。

### 阶段二：数据清洗与划分

* **核心代码**：[`convnext/all_process.py`](./convnext/all_process.py)
* **工程逻辑**：提取 YOLO 裁剪后的图像特征，与官方提供的 `breast-level_annotations.csv` 标签进行严格的路径映射与清洗，并按照合理比例划分训练集与验证集，生成标准化的数据流输入。

### 阶段三：多分类特征提取与训练

* **核心代码**：[`convnext/train.py`](./convnext/train.py) | **配置控制**：[`convnext/config.yaml`](./convnext/config.yaml)
* **工程逻辑**：
  * **架构选型**：由于医学图像特征微小且数据量有限，项目采用参数量精简的 `ConvNeXt-V2-Nano`，防止大模型早期产生严重过拟合。
  * **极限算力压榨**：在显存仅支持物理 Batch Size = 8 的情况下，接入自动混合精度 (`torch.amp.autocast`) 与梯度累加 (`accumulation_steps = 2`)，实现等效 Batch Size = 16 的梯度更新，平滑梯度震荡。
  * **对抗数据不平衡**：基于类别频率计算动态平滑权重，并引入 `Focal Loss` (gamma=2.0)，强制网络将算力倾斜到难以判别的硬样本（BI-RADS 4/5）上。
  * **权重平滑**：引入 `ModelEMA` 维护影子权重，提升验证集的泛化稳定性。

### 阶段四：模型评估与指标可视化

* **核心代码**：[`convnext/evaluate.py`](./convnext/evaluate.py) | [`convnext/evaluate_roc_auc.py`](./convnext/evaluate_roc_auc.py)
* **工程逻辑**：摒弃单一的 Accuracy 指标，通过生成混淆矩阵和提取概率分布的 One-vs-Rest ROC 曲线，全面评估模型在不同分类阈值下的绝对判别能力。

## 3. 实验结果与可视化分析 (Results)

基于上述 Pipeline，我们的最优模型在验证集上达到了 **Macro-F1: 0.49** 的成绩。

### 3.1 混淆矩阵 (Confusion Matrix)

由于临床上 BI-RADS 1（未见异常）与 2（良性病变）的处理意见高度一致（常规随访），本模型在业务逻辑允许的误差范围内，最大程度保留了对 4 类和 5 类高危病变的敏感度。

![Confusion Matrix](./convnext/confusion_matrix.png)

### 3.2 ROC 曲线与 AUC (ROC Curve)
为了消除混淆矩阵的 Argmax 机制陷阱，我们提取了模型在各个类别上的预测概率分布。ROC 曲线客观证明：底层特征提取器已经成功建立了病变的概率边界，BI-RADS 1 的 AUC 达到 0.81，核心的高危评级 BI-RADS 4 AUC 达到 0.68。

![ROC Curve](./convnext/roc_curve_eval.png)

### 3.3 梯度加权类激活图 (Grad-CAM 可解释性)
为了验证模型决策的物理与医学合理性（XAI），我们提取了 ConvNeXt 最后一层空间特征块的梯度并生成热力图。可视化结果客观证明：模型在预测高危恶性病变（BI-RADS 5）时，注意力精准聚焦于实际的病灶区域，而非依赖背景噪声；而在预测完全健康（BI-RADS 1）时，注意力呈现合理的均匀发散。

![Grad-CAM](./convnext/gradcam_comparison.png)

## 4. 消融实验与系统局限性 (Ablation & Limitations)

在项目开发中，我们进行了多组防过拟合策略的对照实验。客观数据表明：**在 `Nano` 级别的极小参数量模型上盲目堆叠强正则化（如大比例的 Random Erasing），会掐断模型原本的特征提取通道，导致健康样本发生灾难性的类别混淆。** 最终的高分模型印证了：在硬件与数据双重受限的物理条件下，赋予轻量级模型最大的特征获取自由度（仅保留轻度 Dropout）是最优解。

**未来优化方向：**

1. **多视角融合**：目前仅使用单视角 2D 图像，缺乏 CC（头足位）和 MLO（内外侧斜位）的空间立体维度印证。
2. **业务逻辑深化**：BI-RADS 评级存在强烈的风险递进关系，后续可将 5 分类转化为“二分类（正常 vs 异常）+ 级联多分类”架构，或引入 Ordinal Regression Loss 减少跨等级误判。

## 5. 快速运行指南 (Quick Start)

**1. 安装环境依赖**

```bash
pip install torch torchvision timm ultralytics pandas numpy scikit-learn matplotlib pyyaml tqdm
```

**2.运行流水线**

```
# 1. 执行目标检测与 ROI 提取
python yolo/data_process.py

# 2. 数据清洗与格式化
python convnext/all_process.py

# 3. 启动模型训练 (配置参数请参考 config.yaml)
python convnext/train.py

# 4. 评估指标与可视化生成
python convnext/evaluate.py
python convnext/evaluate_roc_auc.py

# 5. 生成 Grad-CAM 可解释性热力图
python convnext/gradcam_vis.py
```
