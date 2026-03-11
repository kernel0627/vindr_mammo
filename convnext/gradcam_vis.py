import os
import cv2
import yaml
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import timm
from torchvision import transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


def get_sample_images(csv_path, img_dir):
    """从 CSV 中自动抽取一张 BI-RADS 1 和一张 BI-RADS 5 的图片路径"""
    df = pd.read_csv(csv_path)

    # 严格按照 dataset_loader.py 的逻辑，先过滤掉无效值
    df = df[df['breast_birads'].str.contains('BI-RADS', na=False)].copy()

    # 按照原数据的字符串格式进行精准匹配提取
    sample_1 = df[df['breast_birads'] == 'BI-RADS 1'].iloc[2]
    sample_5 = df[df['breast_birads'] == 'BI-RADS 5'].iloc[5]

    img_path_1 = os.path.join(img_dir, f"{sample_1['image_id']}.png")
    img_path_5 = os.path.join(img_dir, f"{sample_5['image_id']}.png")

    return img_path_1, img_path_5


def preprocess_image(img_path):
    """预处理图片，返回用于叠加热力图的归一化图像和用于模型推理的 Tensor"""
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    # 用于可视化的图像 (0-1 范围的 float32)
    rgb_img = np.float32(img) / 255.0

    # 用于模型输入的 Tensor (严格对齐 dataloader 的 ImageNet 标准归一化)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_tensor = transform(img).unsqueeze(0)

    return rgb_img, input_tensor


def generate_gradcam(config_path="./config.yaml", weight_path="./weights/epoch_48_(best).pth"):
    # 1. 解析配置文件
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 根据 train 代码逻辑读取路径
    path = cfg['paths']
    csv_file_path = path['csv_path']
    img_dir = path['img_dir']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. 初始化模型 (严格对齐 train_model 中的模型结构)
    print("正在加载 ConvNeXt-V2-Nano 模型与权重...")
    model = timm.create_model('convnextv2_nano', pretrained=False, num_classes=5)

    # 3. 加载 EMA 模型权重
    checkpoint = torch.load(weight_path, map_location='cpu', weights_only=True)
    if 'model' in checkpoint:
        model.load_state_dict(checkpoint['model'])
    elif 'state_dict' in checkpoint:
        model.load_state_dict(checkpoint['state_dict'])
    else:
        model.load_state_dict(checkpoint)  # 对应 train 中保存的纯 state_dict

    model = model.to(device)
    model.eval()

    # 4. 设定 Grad-CAM 的目标层 (修复 ConvNeXtStage 索引报错问题)
    target_layers = [model.stages[-1].blocks[-1]]

    # 5. 初始化 Grad-CAM
    cam = GradCAM(model=model, target_layers=target_layers)

    # 6. 获取测试图片
    print("正在从 CSV 中抽取验证图片...")
    path_1, path_5 = get_sample_images(csv_file_path, img_dir)

    # 将高度调整为 8，拉长整体画布比例
    fig, axes = plt.subplots(1, 2, figsize=(12, 8))

    # 类别索引 0 对应 BI-RADS 1，类别索引 4 对应 BI-RADS 5
    for i, (img_path, target_class) in enumerate(zip([path_1, path_5], [0, 4])):
        print(f"正在处理图片: {img_path}")
        rgb_img, input_tensor = preprocess_image(img_path)
        input_tensor = input_tensor.to(device)

        # 指定提取梯度的目标类别
        targets = [ClassifierOutputTarget(target_class)]

        # 生成热力图 (返回的是归一化后的 2D 数组)
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0, :]

        # 将热力图叠加到原图
        visualization = show_cam_on_image(rgb_img, grayscale_cam, use_rgb=True)

        # 绘图
        axes[i].imshow(visualization)
        title = "BI-RADS 1 (Normal)" if target_class == 0 else "BI-RADS 5 (Malignant)"
        # 增加 fontsize 和 pad，确保字体大小合适且与图片有足够间距
        axes[i].set_title(f"{title}\nGrad-CAM Attention", fontsize=14, pad=15)
        axes[i].axis('off')

    output_file = "gradcam_comparison.png"
    plt.tight_layout(pad=3.0)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Grad-CAM 图像已生成并保存至: {output_file}")


if __name__ == "__main__":
    # 确保权重路径准确指向你最优的模型
    generate_gradcam(config_path="./config.yaml", weight_path="./weights/epoch_48_(best).pth")