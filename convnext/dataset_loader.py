import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
from PIL import Image

def prepare_data_split(csv_path, img_dir, val_ratio=0.2):
    df = pd.read_csv(csv_path)
    df = df[df['breast_birads'].str.contains('BI-RADS', na=False)].copy()

    birads_map = {
        'BI-RADS 1': 0, 'BI-RADS 2': 1, 'BI-RADS 3': 2,
        'BI-RADS 4': 3, 'BI-RADS 5': 4
    }
    df['label'] = df['breast_birads'].map(birads_map)

    unique_studies = df['study_id'].unique()
    train_studies, val_studies = train_test_split(unique_studies, test_size=val_ratio, random_state=42)

    train_df = df[df['study_id'].isin(train_studies)].copy()
    val_df = df[df['study_id'].isin(val_studies)].copy()

    train_df['img_path'] = train_df['image_id'].apply(lambda x: os.path.join(img_dir, f"{x}.png"))
    val_df['img_path'] = val_df['image_id'].apply(lambda x: os.path.join(img_dir, f"{x}.png"))

    train_df = train_df[train_df['img_path'].apply(os.path.exists)]
    val_df = val_df[val_df['img_path'].apply(os.path.exists)]

    print(f"划分完成：训练集 {len(train_df)} 张，验证集 {len(val_df)} 张")
    return train_df, val_df


class BreastCancerDataset(Dataset):
    def __init__(self, dataframe, transform=None):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        img_path = self.dataframe.loc[idx, 'img_path']
        label = self.dataframe.loc[idx, 'label']

        image = Image.open(img_path).convert('RGB')

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.long)


def get_dataloaders(train_df, val_df, batch_size=16):
    train_transform = transforms.Compose([
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_dataset = BreastCancerDataset(train_df, transform=train_transform)
    val_dataset = BreastCancerDataset(val_df, transform=val_transform)

    class_counts = train_df['label'].value_counts().sort_index().values
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[label] for label in train_df['label']]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    return train_loader, val_loader

if __name__ == "__main__":
    CSV_PATH = "./breast-level_annotations.csv"
    IMG_DIR = "./all_images"
    train_df, val_df = prepare_data_split(CSV_PATH, IMG_DIR)
    train_loader, val_loader = get_dataloaders(train_df, val_df, batch_size=16)
    for images, labels in train_loader:
        print("Batch image shape:", images.shape)
        print("Batch labels shape:", labels.shape)
        break