import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import timm
from dataset_loader import prepare_data_split, get_dataloaders
import yaml


def plot_confusion_matrix(config_path="config.yaml"):
    """
    加载指定的权重文件，在验证集上进行推理，并打印分类报告与绘制混淆矩阵热力图。
    """
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg['paths']
    csv_path = paths['csv_path']
    img_dir = paths['img_dir']
    weight_path = paths['weight_path']

    print("正在加载数据和模型...")
    train_df, val_df = prepare_data_split(csv_path, img_dir)
    _, val_loader = get_dataloaders(train_df, val_df, batch_size=8)

    # 初始化模型结构
    model = timm.create_model('convnextv2_nano', pretrained=False, num_classes=5)

    in_features = model.head.fc.in_features
    model.head.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 5)
    )

    if not os.path.exists(weight_path):
        print(f"找不到权重文件: {weight_path}")
        return

    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=True)

    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    model.eval()

    all_preds = []
    all_labels = []

    print("开始在验证集上执行推理...")
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            # 开启混合精度推理，提升速度
            with torch.amp.autocast('cuda'):
                outputs = model(images)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    class_names = ['BI-RADS 1', 'BI-RADS 2', 'BI-RADS 3', 'BI-RADS 4', 'BI-RADS 5']

    # 1. 打印详细分类报告
    print("\n" + "=" * 40)
    print("评估指标报告 (Classification Report):")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))
    print("=" * 40 + "\n")

    # 2. 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2, 3, 4])

    # 3. 绘制热力图
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)

    plt.title('Confusion Matrix on Validation Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    # 保存图片
    output_png = 'confusion_matrix3.png'
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"混淆矩阵已计算完毕，图片已保存为: {output_png}")


if __name__ == "__main__":
    plot_confusion_matrix("./config.yaml")