import os
import ast
import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm
from pydicom import dcmread
from ultralytics import YOLO

def prepare_meta_dict(anno_csv, meta_csv):
    """
    专门负责处理 CSV 文件的函数。
    读取标注表和元数据表，统一列名，并基于 image_id 进行合并，
    最终返回一个可以直接通过 image_id 查询所有属性的字典。
    """
    print("正在读取并合并 CSV 配置文件...")
    # 1. 读取两个 CSV 文件
    anno_df = pd.read_csv(anno_csv)
    meta_df = pd.read_csv(meta_csv)

    # 2. 统一关键列名
    if 'SOP Instance UID' in meta_df.columns:
        meta_df = meta_df.rename(columns={'SOP Instance UID': 'image_id'})

    # 3. 将两个表基于 image_id 进行合并
    merged_df = pd.merge(anno_df, meta_df, on='image_id', how='inner')

    # 4. 转换为以 image_id 为键的字典
    meta_dict = merged_df.set_index('image_id').to_dict('index')
    return meta_dict

def letterbox_for_classification(image, target_h=1024, target_w=512):
    """
    针对分类网络(ConvNeXt)的等比例缩放与黑边填充 (Padding)。
    """
    ih, iw = image.shape
    scale = min(target_w / iw, target_h / ih)
    nw = int(iw * scale)
    nh = int(ih * scale)

    # 等比缩小或放大
    image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)

    # 创建目标尺寸的纯黑背景
    new_image = np.zeros((target_h, target_w), dtype=np.uint8)

    # 居中贴合
    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    new_image[top:top + nh, left:left + nw] = image
    return new_image

def process_all_dicoms_for_classification(dicom_dir, anno_csv, meta_csv, yolo_weights_path, output_dir):
    """
    全量数据推理与物理裁剪主控函数。
    """
    # 1. 调用独立函数，获取合并后的完整信息字典
    meta_dict = prepare_meta_dict(anno_csv, meta_csv)

    # 2. 加载训练好的 YOLOv11 模型
    print("正在加载 YOLO 目标检测模型...")
    model = YOLO(yolo_weights_path)

    os.makedirs(output_dir, exist_ok=True)

    image_ids = list(meta_dict.keys())
    print(f"共发现 {len(image_ids)} 张待处理的 DICOM 图像...")

    for img_uid in tqdm(image_ids, desc="推理与裁剪进度"):
        study_id = meta_dict[img_uid]['study_id']
        dicom_path = os.path.join(dicom_dir, 'images', study_id, img_uid + '.dicom')
        out_fn = os.path.join(output_dir, img_uid + '.png')

        if os.path.exists(out_fn) or not os.path.exists(dicom_path):
            continue

        try:
            # ================= 阶段一：DICOM 解码与像素标准化 =================
            dicom = dcmread(dicom_path)
            image = dicom.pixel_array.astype(np.float32)
            orig_h, orig_w = image.shape

            window = np.array(ast.literal_eval(str(meta_dict[img_uid]['Window Width'])))
            level = np.array(ast.literal_eval(str(meta_dict[img_uid]['Window Center'])))

            if meta_dict[img_uid]["Manufacturer's Model Name"] in ['GIOTTO IMAGE 3DL', 'GIOTTO CLASS']:
                window, level = window[0], level[0]

            if meta_dict[img_uid]['Photometric Interpretation'] == 'MONOCHROME1':
                level = np.max(image) - level
                image = np.max(image) - image

            min_val, max_val = level - (window / 2.0), level + (window / 2.0)
            image = np.clip(image, min_val, max_val)

            image_8bit = (np.clip((image - min_val) / (max_val - min_val), 0, 1) * 255.0).astype(np.uint8)

            # ================= 阶段二：目标检测与物理裁剪 =================
            img_rgb = cv2.cvtColor(image_8bit, cv2.COLOR_GRAY2RGB)

            results = model.predict(source=img_rgb, imgsz=640, conf=0.5, verbose=False)

            boxes = results[0].boxes
            if len(boxes) > 0:
                best_box = boxes[0].xyxy[0].cpu().numpy()
                x_min, y_min, x_max, y_max = map(int, best_box)

                x_min, y_min = max(0, x_min), max(0, y_min)
                x_max, y_max = min(orig_w, x_max), min(orig_h, y_max)

                cropped_img = image_8bit[y_min:y_max, x_min:x_max]
            else:
                print(f"警告: {img_uid} 漏检，保留原图。")
                cropped_img = image_8bit

            # ================= 阶段三：分类数据集组装与多视角对齐 =================
            if meta_dict[img_uid].get('laterality') == 'R':
                cropped_img = cv2.flip(cropped_img, 1)

            final_img = letterbox_for_classification(cropped_img, target_h=1024, target_w=512)

            cv2.imwrite(out_fn, final_img)

        except Exception as e:
            print(f"处理 {img_uid} 时发生错误: {e}")

if __name__ == "__main__":
    DICOM_DIR = "H:/vindr-mammo"
    ANNO_CSV = "H:/vindr-mammo/breast-level_annotations.csv"
    META_CSV = "H:/vindr-mammo/metadata.csv"
    YOLO_WEIGHTS = "../yolo/runs/detect/breast_detection/yolo11n_crop4/weights/best.pt"
    OUTPUT_DIR = "./all_images"

    process_all_dicoms_for_classification(DICOM_DIR, ANNO_CSV, META_CSV, YOLO_WEIGHTS, OUTPUT_DIR)