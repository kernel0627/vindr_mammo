import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from tqdm import tqdm
import timm
import yaml
from sklearn.metrics import precision_recall_fscore_support
from dataset_loader import prepare_data_split, get_dataloaders


# ================= 1. Focal Loss 模块 =================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha  # 传入的平滑类别权重 Tensor
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ================= 2. EMA 模型管理模块 =================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        # 深度复制当前模型作为 EMA 基础
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()  # EMA 模型永远处于评估模式
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
                # 更新公式: ema = decay * ema + (1 - decay) * param
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)


def train_model(config_path="./config.yaml", num_epochs=50, patience=10):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    path = cfg['paths']
    csv_path = path['csv_path']
    img_dir = path['img_dir']
    print("正在初始化数据管道...")
    train_df, val_df = prepare_data_split(csv_path, img_dir)
    train_loader, val_loader = get_dataloaders(train_df, val_df, batch_size=4)

    accumulation_steps = 4

    print("正在加载 ConvNeXt-V2-Nano 预训练模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = timm.create_model('convnextv2_nano', pretrained=True, num_classes=5)
    model = model.to(device)

    # 初始化 EMA 模型
    ema = ModelEMA(model, decay=0.999)

    # 两阶段控制：前 2 个 Epoch 冻结骨干网络，仅允许训练分类头
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False

    # 计算开平方根后的平滑类别权重
    class_counts = train_df['label'].value_counts().sort_index().values
    smoothed_weights = 1.0 / np.sqrt(class_counts)
    smoothed_weights = smoothed_weights / np.sum(smoothed_weights) * len(class_counts)
    alpha_tensor = torch.tensor(smoothed_weights, dtype=torch.float32).to(device)

    criterion = FocalLoss(alpha=alpha_tensor, gamma=2.0)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4, weight_decay=1e-2)

    # 混合精度缩放器 (AMP)
    scaler = torch.cuda.amp.GradScaler()

    save_dir = "weights"
    os.makedirs(save_dir, exist_ok=True)
    best_val_f1 = 0.0
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        current_epoch = epoch + 1
        print(f"\nEpoch {current_epoch}/{num_epochs}")
        print("-" * 30)

        # 第 3 轮解冻网络并大幅降学习率
        if current_epoch == 3:
            print(">>> 结束头部预热，解冻全局网络层，学习率降至 1e-5 <<<")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=1e-5, weight_decay=1e-2)

        # ---------------- 训练阶段 ----------------
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()  # 每一轮开始前确保梯度清零

        for i, (images, labels) in enumerate(tqdm(train_loader, desc="Training")):
            images, labels = images.to(device), labels.to(device)

            # 启用 AMP 混合精度前向传播
            with torch.cuda.amp.autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                # 配合梯度累加，按步数缩放单次 Loss
                loss = loss / accumulation_steps

            # 缩放后的反向传播
            scaler.scale(loss).backward()

            # 当达到累加步数，或者遍历到最后一个 batch 时，执行参数更新
            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                # 在主模型执行 optimizer.step() 之后，同步更新 EMA 模型权重
                ema.update(model)

            # 还原 Loss 数值用于统计
            train_loss += loss.item() * accumulation_steps * images.size(0)

        epoch_train_loss = train_loss / len(train_df)

        # ---------------- 验证阶段 (强制使用 EMA 模型) ----------------
        # 验证时不再使用剧烈波动的主模型，而是采用平滑后的 EMA 模型
        ema.ema_model.eval()
        val_loss = 0.0
        all_val_preds = []
        all_val_labels = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation (EMA)"):
                images, labels = images.to(device), labels.to(device)

                # 验证也采用 AMP 加速推理
                with torch.cuda.amp.autocast():
                    outputs = ema.ema_model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)

                all_val_preds.extend(predicted.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_df)

        # 计算 Macro 级别的 Precision, Recall 和 F1-Score
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_val_labels, all_val_preds, average='macro', zero_division=0
        )

        print(f"Train Loss: {epoch_train_loss:.4f} | Val (EMA) Loss: {epoch_val_loss:.4f}")
        print(f"Val Macro-Precision: {precision:.4f} | Val Macro-Recall: {recall:.4f} | Val Macro-F1: {f1:.4f}")

        # ---------------- 模型保存与早停控制 ----------------
        current_save_path = os.path.join(save_dir, f"epoch_{current_epoch}.pth")

        # 使用 Macro-F1 作为最优权重的保存标准，并保存的是 EMA 模型参数
        if f1 > best_val_f1:
            best_val_f1 = f1
            epochs_no_improve = 0
            current_save_path = os.path.join(save_dir, f"epoch_{current_epoch}_(best).pth")
            torch.save(ema.ema_model.state_dict(), current_save_path)
            print(f"验证集 Macro-F1 提升！EMA 模型已保存至 {current_save_path}")
        else:
            torch.save(ema.ema_model.state_dict(), current_save_path)
            epochs_no_improve += 1
            print(f"EMA 模型已保存至 {current_save_path}。Macro-F1 未提升 ({epochs_no_improve}/{patience})")

        # 前 2 个 Epoch 为冻结预热期，不计入早停判断
        if epochs_no_improve >= patience and current_epoch > 2:
            print(f"\n触发早停机制，连续 {patience} 个 Epoch 核心指标 (Macro-F1) 未提升，训练结束。")
            break

    print(f"\n训练流程全部结束，最佳验证集 Macro-F1 分数为: {best_val_f1:.4f}")


if __name__ == "__main__":
    train_model('config.yaml')