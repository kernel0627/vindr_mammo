import os
import copy
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from tqdm import tqdm
import timm
from sklearn.metrics import precision_recall_fscore_support
from dataset_loader import prepare_data_split, get_dataloaders


# ================= 0. 全局随机种子固定 =================
def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================= 1. Focal Loss 模块 =================
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, weight=self.alpha, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean': return focal_loss.mean()
        elif self.reduction == 'sum': return focal_loss.sum()
        return focal_loss


# ================= 2. EMA 模型管理模块 =================
class ModelEMA:
    def __init__(self, model, decay=0.999):
        self.ema_model = copy.deepcopy(model)
        self.ema_model.eval()
        self.decay = decay

    def update(self, model):
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1 - self.decay)


def train_model(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg['paths']
    globals_cfg = cfg['globals']
    model_cfg = cfg['model']
    opt_cfg = cfg['optimizer']

    set_seed(globals_cfg['seed'])

    print("正在初始化数据管道...")
    train_df, val_df = prepare_data_split(paths['csv_path'], paths['img_dir'])
    train_loader, val_loader = get_dataloaders(train_df, val_df, batch_size=globals_cfg['batch_size'])
    accumulation_steps = globals_cfg['accumulation_steps']

    print("正在加载 ConvNeXt-V2-Nano 预训练模型...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = timm.create_model('convnextv2_nano', pretrained=True, num_classes=5)

    # 重构分类头
    in_features = model.head.fc.in_features
    model.head.fc = nn.Sequential(
        nn.Dropout(p=model_cfg['dropout_p']),
        nn.Linear(in_features, 5)
    )
    model = model.to(device)

    ema = ModelEMA(model, decay=0.999)

    # 初始控制：前 2 个 Epoch 冻结所有特征层，只训练分类头
    for name, param in model.named_parameters():
        if 'head' not in name:
            param.requires_grad = False

    class_counts = train_df['label'].value_counts().sort_index().values
    smoothed_weights = 1.0 / np.sqrt(class_counts)
    smoothed_weights = smoothed_weights / np.sum(smoothed_weights) * len(class_counts)
    alpha_tensor = torch.tensor(smoothed_weights, dtype=torch.float32).to(device)

    criterion = FocalLoss(alpha=alpha_tensor, gamma=2.0)

    # 初始优化器
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=opt_cfg['base_lr'], weight_decay=opt_cfg['weight_decay'])
    scaler = torch.amp.GradScaler('cuda')

    save_dir = paths['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    best_val_f1 = 0.0
    epochs_no_improve = 0
    num_epochs = globals_cfg['num_epochs']
    patience = globals_cfg['patience']

    for epoch in range(num_epochs):
        current_epoch = epoch + 1
        print(f"\nEpoch {current_epoch}/{num_epochs}")
        print("-" * 30)

        if current_epoch == 3:
            print(f">>> 逐步解冻阶段 1：解冻深层特征块 (stages.3)，学习率降至 {opt_cfg['step_lr']} <<<")
            for name, param in model.named_parameters():
                if 'stages.3' in name:
                    param.requires_grad = True
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=opt_cfg['step_lr'], weight_decay=opt_cfg['weight_decay'])

        elif current_epoch == 8:
            print(f">>> 逐步解冻阶段 2：解冻中层特征块 (stages.2) <<<")
            for name, param in model.named_parameters():
                if 'stages.2' in name:
                    param.requires_grad = True
            optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=opt_cfg['step_lr'], weight_decay=opt_cfg['weight_decay'])

        elif current_epoch == 13:
            print(f">>> 逐步解冻阶段 3：解冻全局特征层 <<<")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = optim.AdamW(model.parameters(), lr=opt_cfg['step_lr'], weight_decay=opt_cfg['weight_decay'])
        # ========================================================================

        # ---------------- 训练阶段 ----------------
        model.train()
        train_loss = 0.0
        optimizer.zero_grad()

        for i, (images, labels) in enumerate(tqdm(train_loader, desc="Training")):
            images, labels = images.to(device), labels.to(device)

            with torch.amp.autocast('cuda'):
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss = loss / accumulation_steps

            scaler.scale(loss).backward()

            if (i + 1) % accumulation_steps == 0 or (i + 1) == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                ema.update(model)

            train_loss += loss.item() * accumulation_steps * images.size(0)

        epoch_train_loss = train_loss / len(train_df)

        ema.ema_model.eval()
        val_loss = 0.0
        all_val_preds = []
        all_val_labels = []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="Validation (EMA)"):
                images, labels = images.to(device), labels.to(device)

                with torch.amp.autocast('cuda'):
                    outputs = ema.ema_model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, 1)

                all_val_preds.extend(predicted.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_loss / len(val_df)

        precision, recall, f1, _ = precision_recall_fscore_support(
            all_val_labels, all_val_preds, average='macro', zero_division=0
        )

        print(f"Train Loss: {epoch_train_loss:.4f} | Val (EMA) Loss: {epoch_val_loss:.4f}")
        print(f"Val Macro-Precision: {precision:.4f} | Val Macro-Recall: {recall:.4f} | Val Macro-F1: {f1:.4f}")

        # ---------------- 模型保存与早停控制 ----------------
        current_save_path = os.path.join(save_dir, f"epoch_{current_epoch}.pth")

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

        if epochs_no_improve >= patience and current_epoch > 5:
            print(f"\n触发早停机制，连续 {patience} 个 Epoch 核心指标 (Macro-F1) 未提升，训练结束。")
            break

    print(f"\n训练流程全部结束，最佳验证集 Macro-F1 分数为: {best_val_f1:.4f}")


if __name__ == "__main__":
    train_model("config.yaml")