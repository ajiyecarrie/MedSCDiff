# dataset/dataset_cyclegan.py

import os
import re
import numpy as np
from skimage import io as io, transform as tfm
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import cv2


# ------------- 公共变换（保持你原来的逻辑，注意保留所有键） -------------
class Resize:
    def __init__(self, size):
        self.size = (size, size) if isinstance(size, int) else size

    def __call__(self, sample):
        A = sample['t1']
        B = sample['t2']
        A = tfm.resize(A, self.size)
        B = tfm.resize(B, self.size)
        sample['t1'] = A
        sample['t2'] = B
        return sample

class RandomFlip:
    def __call__(self, sample):
        A = sample['t1']
        B = sample['t2']
        if np.random.random() > 0.5:
            A = np.fliplr(A).copy()
            B = np.fliplr(B).copy()
        sample['t1'] = A
        sample['t2'] = B
        return sample

class ToTensor:
    def __call__(self, sample):
        A = sample['t1']
        B = sample['t2']
        if A.ndim == 2:
            A = np.expand_dims(A, axis=2)
        if B.ndim == 2:
            B = np.expand_dims(B, axis=2)
        A = torch.tensor(np.transpose(A, (2, 0, 1)), dtype=torch.float)
        B = torch.tensor(np.transpose(B, (2, 0, 1)), dtype=torch.float)
        sample['t1'] = A
        sample['t2'] = B
        return sample

class Normalize:
    def __init__(self, mean=[0.5], std=[0.5]):
        self.mean = torch.tensor(mean, dtype=torch.float)
        self.std = torch.tensor(std, dtype=torch.float)

    def __call__(self, sample):
        A = sample['t1']
        B = sample['t2']
        A = (A - self.mean[:, None, None]) / self.std[:, None, None]
        B = (B - self.mean[:, None, None]) / self.std[:, None, None]
        sample['t1'] = A
        sample['t2'] = B
        return sample

def natural_sort(files):
    return sorted(files, key=lambda x: [int(s) if s.isdigit() else s.lower()
                                        for s in re.split(r'(\d+)', x)])

# ------------- Unpaired 版本：训练用，T2 每次随机选 -------------
class CycleGANDatasetUnpaired(Dataset):
    def __init__(self, data_path, split, transforms):
        self.transforms = transforms

        self.root = os.path.join(data_path, split)
        self.t1_dir = os.path.join(self.root, 't1')
        self.t2_dir = os.path.join(self.root, 't2')

        print(f"[Unpaired] 加载 {split} 数据的根目录：{self.t1_dir}")
        print(f"[Unpaired] 加载 {split} 数据的根目录：{self.t2_dir}")

        self.t1_files = natural_sort([f for f in os.listdir(self.t1_dir)
                                      if f.endswith(('png', 'jpg', 'jpeg'))])
        self.t2_files = natural_sort([f for f in os.listdir(self.t2_dir)
                                      if f.endswith(('png', 'jpg', 'jpeg'))])

        self.len = len(self.t1_files)
        if self.len == 0 or len(self.t2_files) == 0:
            raise ValueError(f"T1 或 T2 目录中无有效图像文件")

        print(f"T1 数量: {len(self.t1_files)}, T2 数量: {len(self.t2_files)}")

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        # T1 用顺序索引
        t1_idx = idx % len(self.t1_files)
        # T2 每次随机一个
        t2_idx = np.random.randint(0, len(self.t2_files))

        t1_path = os.path.join(self.t1_dir, self.t1_files[t1_idx])
        t2_path = os.path.join(self.t2_dir, self.t2_files[t2_idx])

        t1 = io.imread(t1_path) / 255.0
        t2 = io.imread(t2_path) / 255.0

        sample = {
            't1': t1,
            't2': t2,
            # 为了调试/可视化，也可以保存文件名
            'name_T1': self.t1_files[t1_idx],
            'name_T2': self.t2_files[t2_idx],
        }
        if self.transforms:
            sample = self.transforms(sample)
        return sample
    
class CycleGANDatasetPaired(Dataset):
    def __init__(self, data_path, split, transforms):
        self.transforms = transforms

        self.root = os.path.join(data_path, "train")
        self.t1_dir = os.path.join(self.root, 't1')
        self.t2_dir = os.path.join(self.root, 't2')

        print(f"[Paired] 加载 {split} 数据的根目录：{self.t1_dir}")
        print(f"[Paired] 加载 {split} 数据的根目录：{self.t2_dir}")

        self.t1_files = natural_sort([f for f in os.listdir(self.t1_dir)
                                      if f.endswith(('png', 'jpg', 'jpeg'))])
        self.t2_files = natural_sort([f for f in os.listdir(self.t2_dir)
                                      if f.endswith(('png', 'jpg', 'jpeg'))])

        if len(self.t1_files) != len(self.t2_files):
            print("[Paired] 警告：T1/T2 数量不一致，按较短长度截断配对")
        self.len = min(len(self.t1_files), len(self.t2_files))
        if self.len == 0:
            raise ValueError("配对数据集为空")

        print(f"配对样本数: {self.len}")

    def __len__(self):
        return self.len

    def __getitem__(self, idx):
        t1_filename = self.t1_files[idx]
        t2_filename = self.t2_files[idx]

        t1_path = os.path.join(self.t1_dir, t1_filename)
        t2_path = os.path.join(self.t2_dir, t2_filename)

        t1 = io.imread(t1_path) / 255.0
        t2 = io.imread(t2_path) / 255.0

        sample = {
            't1': t1,
            't2': t2,
            'name_T1': t1_filename,
            'name_T2': t2_filename,
        }
        if self.transforms:
            sample = self.transforms(sample)
        return sample


def prepare_dataset(data_path, resize_size, split="train",
                    batch_size=8, num_workers=8, paired_for="val_test"):
    """
    paired_for:
      - "val_test": train 用 unpaired，val/test 用 paired（推荐）
      - "all_paired": 全部用 paired
      - "all_unpaired": 全部用 unpaired（不建议持久评估）
    """
    if split == "train":
        transforms = T.Compose([
            Resize(resize_size),
            RandomFlip(),
            ToTensor(),
            Normalize()
        ])
        if paired_for == "all_paired":
            dataset_cls = CycleGANDatasetPaired
        else:
            dataset_cls = CycleGANDatasetUnpaired  # 训练默认用 unpaired
    else:
        transforms = T.Compose([
            Resize(resize_size),
            ToTensor(),
            Normalize()
        ])
        if paired_for in ["val_test", "all_paired"]:
            dataset_cls = CycleGANDatasetPaired   # val/test 用配对
        else:
            dataset_cls = CycleGANDatasetUnpaired

    dataset = dataset_cls(
        data_path=data_path,
        split=split,
        transforms=transforms
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        pin_memory=True
    )