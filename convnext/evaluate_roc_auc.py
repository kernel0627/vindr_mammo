import os
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize
from tqdm import tqdm
import timm
from dataset_loader import prepare_data_split, get_dataloaders
import yaml

def plot_roc_curve(config_path="config.yaml"):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    paths = cfg['paths']
    csv_path = paths['csv_path']
    img_dir = paths['img_dir']
    weight_path = paths['weight_path']

    print("正在加载数据和模型...")
    train_df, val_df = prepare_data_split(csv_path, img_dir)
    _, val_loader = get_dataloaders(train_df, val_df, batch_size=8)

    # 1. 核心修改：移除自定义的 head.fc，确保模型结构与 train_model 完全一致
    model = timm.create_model('convnextv2_nano', pretrained=False, num_classes=5)

    if not os.path.exists(weight_path):
        print(f"找不到权重文件: {weight_path}")
        return

    # 2. 加载权重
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

    all_probs = []
    all_labels = []

    print("开始在验证集上执行推理以计算概率...")
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            with torch.amp.autocast('cuda'):
                outputs = model(images)
                # 使用 softmax 将模型输出的 logits 转换为概率分布
                probs = torch.softmax(outputs, dim=1)

            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # 将多分类标签二值化处理，用于 One-vs-Rest ROC 计算
    n_classes = 5
    binarized_labels = label_binarize(all_labels, classes=[0, 1, 2, 3, 4])
    class_names = ['BI-RADS 1', 'BI-RADS 2', 'BI-RADS 3', 'BI-RADS 4', 'BI-RADS 5']

    # 计算每一类的 ROC 和 AUC
    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(binarized_labels[:, i], all_probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # 绘制所有类别的 ROC 曲线
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'orange', 'green', 'red', 'purple']
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'{class_names[i]} (AUC = {roc_auc[i]:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) for Multi-Class')
    plt.legend(loc="lower right")

    output_png = 'roc_curve_eval1.png'
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    print(f"ROC曲线与AUC计算完毕，图片已保存为: {output_png}")

if __name__ == "__main__":
    plot_roc_curve("./config.yaml")