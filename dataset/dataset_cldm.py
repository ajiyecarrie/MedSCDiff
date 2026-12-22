import os
import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class prepare_dataset(Dataset):
    
    def __init__(self, csv_path, image_size=256, target_norm_range=(-1.0, 1.0), condition_norm_range=(-1.0, 1.0)):
        super().__init__()
        self.df = pd.read_csv(csv_path, encoding="gbk")
        required_cols = ["target", "source", "mask", "caption"]
        assert all(col in self.df.columns for col in required_cols), f"CSV必须包含列：{required_cols}"
        
        self.image_size = image_size
        self.target_min, self.target_max = target_norm_range
        self.cond_min, self.cond_max = condition_norm_range

    def _normalize_path(self, path):
        path = path.replace("\\", "/") 
        path = os.path.normpath(path) 
        return path

    def _load_and_preprocess_image(self, full_image_path, norm_min, norm_max):
        
        full_image_path = self._normalize_path(full_image_path)
        image = cv2.imread(full_image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"无法读取图像（路径不存在/格式错误）：{full_image_path}")
        
        image = cv2.resize(image, (self.image_size, self.image_size))
        # image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0 
        image = image * (norm_max - norm_min) + norm_min
        # 增加一个通道维度 -> [H, W, 1]
        image = np.expand_dims(image, axis=-1)
        return image

    def _load_and_preprocess_mask(self, full_mask_path):
        
        full_mask_path = self._normalize_path(full_mask_path)
        # mask = cv2.imread(full_mask_path, cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(full_mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"无法读取掩码（路径不存在/格式错误）：{full_mask_path}")
        
        mask = cv2.resize(mask, (self.image_size, self.image_size))
        # [H, W, 1]
        mask = np.expand_dims(mask, axis=-1)
        mask = mask.astype(np.float32) / 255.0
        mask = mask * (self.cond_max - self.cond_min) + self.cond_min
        
        return mask

    def __len__(self):
        
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        # 1. 直接获取完整路径/文本（无需拼接）
        full_target_path = self._normalize_path(row["target"])
        full_source_path = self._normalize_path(row["source"])
        full_mask_path = self._normalize_path(row["mask"])
        text_prompt = row["caption"]    # 文本提示词（直接读取）

        # 2. 加载并预处理各图像
        target_image = self._load_and_preprocess_image(full_target_path, self.target_min, self.target_max)  # 目标图像（target）：归一化到[-1,1]
        source_cond = self._load_and_preprocess_image(full_source_path, self.cond_min, self.cond_max)  # 源图像条件（source）：归一化到[0,1]
        mask_cond = self._load_and_preprocess_mask(full_mask_path)  # 掩码条件（mask）：专用预处理

        combined_cond = np.concatenate([source_cond, mask_cond], axis=2)  # [512,512,6]
        # combined_cond = source_cond

        # 4. 返回处理后的样本
        return {
            "target": target_image,       # 目标图像（np.float32, [512,512,3]）
            "source_cond": source_cond, # 源图像条件
            "mask_cond": mask_cond,     # 掩码条件
            "text_cond": text_prompt,   # 文本条件
            "hint": combined_cond,  # 传给ControlNet
            "target_path": full_target_path,  # 可选：返回完整路径，便于调试
            "idx": idx                  # 可选：返回索引
        }


# -------------------------- 测试代码（验证可用性）--------------------------
if __name__ == "__main__":
    # 配置参数（仅需CSV路径，无需根目录）
    CSV_PATH = "/disk/cx/dataset/BraTS2023/t1-t2_val.csv"  # 替换为你的CSV完整路径

    # 创建数据集实例
    dataset = prepare_dataset(
        csv_path=CSV_PATH,
        image_size=256
    )

    # 测试加载单个样本
    sample = dataset[0]
    print("✅ 样本加载成功！")
    print(f"目标图像shape：{sample['target'].shape}，范围：[{sample['target'].min():.2f}, {sample['target'].max():.2f}]")
    print(f"源图像条件shape：{sample['source_cond'].shape}，范围：[{sample['source_cond'].min():.2f}, {sample['source_cond'].max():.2f}]")
    print(f"掩码条件shape：{sample['mask_cond'].shape}，范围：[{sample['mask_cond'].min():.2f}, {sample['mask_cond'].max():.2f}]")
    print(f"文本条件：{sample['text_cond']}")
    print(f"目标图像完整路径：{sample['target_path']}")

    # 测试DataLoader批量加载
    from torch.utils.data import DataLoader
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    batch = next(iter(dataloader))
    print(f"\n✅ DataLoader批量加载成功！")
    print(f"批量target shape：{batch['target'].shape}")  # [batch_size, 512, 512, 3]
    print(f"批量text_cond长度：{len(batch['text_cond'])}")  # batch_size

