import os
import json
import ast
import pandas as pd
import numpy as np
import cv2
from tqdm import tqdm
from pydicom import dcmread

def process_single_json(json_path, split_name, dicom_dir, meta_dict, output_dir):
    with open(json_path, 'r') as f:
        coco_data = json.load(f)

    img_dict = {img['id']: img for img in coco_data['images']}
    annotations = coco_data['annotations']

    print(f"开始处理 {split_name} 数据集，共包含 {len(annotations)} 张图片...")

    for ann in tqdm(annotations):
        img_info = img_dict[ann['image_id']]
        img_uid = os.path.basename(img_info['file_name']).replace('.dicom', '')

        # 从合并后的字典中匹配信息
        if img_uid not in meta_dict:
            continue

        study_id = meta_dict[img_uid]['study_id']
        dicom_path = os.path.join(dicom_dir, 'images', study_id, img_uid + '.dicom')

        if not os.path.exists(dicom_path):
            continue

        # ================= DICOM 图像预处理 =================
        dicom = dcmread(dicom_path)
        image = dicom.pixel_array.astype(np.float32)

        # 提取窗宽窗位
        window = np.array(ast.literal_eval(str(meta_dict[img_uid]['Window Width'])))
        level = np.array(ast.literal_eval(str(meta_dict[img_uid]['Window Center'])))

        if meta_dict[img_uid]["Manufacturer's Model Name"] in ['GIOTTO IMAGE 3DL', 'GIOTTO CLASS']:
            window, level = window[0], level[0]

        # 极性反转
        if meta_dict[img_uid]['Photometric Interpretation'] == 'MONOCHROME1':
            level = np.max(image) - level
            image = np.max(image) - image

        min_val, max_val = level - (window / 2.0), level + (window / 2.0)
        image = np.clip(image, min_val, max_val)
        image = (np.clip((image - min_val) / (max_val - min_val), 0, 1) * 255.0).astype(np.uint8)

        # ================= 坐标转换与同步翻转 =================
        orig_w = img_info['width']
        orig_h = img_info['height']
        x_min, y_min, bbox_w, bbox_h = ann['bbox']

        # 获取左右方向，如果为右（R）则翻转图像和 X 坐标
        if meta_dict[img_uid].get('laterality') == 'R':
            image = cv2.flip(image, 1)
            x_min = orig_w - (x_min + bbox_w)

        x_center = (x_min + bbox_w / 2.0) / orig_w
        y_center = (y_min + bbox_h / 2.0) / orig_h
        norm_w = bbox_w / orig_w
        norm_h = bbox_h / orig_h

        # ================= 保存文件 =================
        img_out_path = os.path.join(output_dir, 'images', split_name, img_uid + '.png')
        cv2.imwrite(img_out_path, image)

        txt_out_path = os.path.join(output_dir, 'labels', split_name, img_uid + '.txt')
        with open(txt_out_path, 'w') as f:
            f.write(f"0 {x_center} {y_center} {norm_w} {norm_h}\n")


def generate_yolo_dataset_detailed(train_json, test_json, dicom_dir, annotation_csv, meta_csv, output_dir):
    # 1. 分别读取两个 CSV
    anno_df = pd.read_csv(annotation_csv)
    meta_df = pd.read_csv(meta_csv)

    # 统一关键列名并合并
    if 'SOP Instance UID' in meta_df.columns:
        meta_df = meta_df.rename(columns={'SOP Instance UID': 'image_id'})

    # 将两个表基于 image_id 进行合并
    merged_df = pd.merge(anno_df, meta_df, on='image_id', how='inner')
    meta_dict = merged_df.set_index('image_id').to_dict('index')

    for split in ['train', 'val']:
        os.makedirs(os.path.join(output_dir, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'labels', split), exist_ok=True)

    process_single_json(train_json, 'train', dicom_dir, meta_dict, output_dir)
    process_single_json(test_json, 'val', dicom_dir, meta_dict, output_dir)

    print("YOLO 数据集生成完毕！")


if __name__ == "__main__":
    TRAIN_JSON = "./train.json"
    TEST_JSON = "./test.json"
    DICOM_DIR = "H:/vindr-mammo" # dicom元数据
    ANNO_CSV = "H:/vindr-mammo/breast-level_annotations.csv"
    META_CSV = "H:/vindr-mammo/metadata.csv"
    OUTPUT_DIR = "./images"

    generate_yolo_dataset_detailed(TRAIN_JSON, TEST_JSON, DICOM_DIR, ANNO_CSV, META_CSV, OUTPUT_DIR)