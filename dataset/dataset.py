# import hydra
# import numpy as np
# import os
# from pathlib import Path 
# from torch.utils.data import DataLoader, Dataset

# from monai.utils import set_determinism
# from monai.transforms import (
#     AsDiscrete,
#     LoadImage,
#     EnsureChannelFirstd,
#     Compose,
#     CropForegroundd,
#     LoadImaged,
#     Orientationd,
#     RandCropByPosNegLabeld,
#     ScaleIntensityRanged,
#     ScaleIntensityd,
#     NormalizeIntensityd,
#     Spacingd,
#     EnsureType,
#     Resized,
#     # Resize2Dd,
#     SaveImage,
#     ToTensord,
#     Lambdad,
#     SqueezeDimd
# )
# import monai.transforms as mt

# from monai.networks.layers import Norm
# from monai.data import CacheDataset, list_data_collate, decollate_batch, Dataset

# import cv2
# import torchvision.transforms as T
# from skimage import io as io, transform as tfm

# def prepare_dataset(data_path, resize_size, split="train"):
#     data_list = sorted(Path(data_path).glob("*.png"))
#     data_dicts = []
    
#     for image in data_list:
#         tmp = {"image": image}
#         # tmp = {"image_T1": image}
#         data_dicts.append(tmp)
    
#     if split == "train":
#         split_dir = os.path.join(data_path, "train/image_T2")
#     else:
#         split_dir = os.path.join(data_path, "test/image_T2")
#         # split_dir = os.path.join(data_path, "test/image_T1")
#     valid_suffixes = (".png", ".jpg", ".jpeg") 
#     for filename in os.listdir(split_dir):
#         if filename.lower().endswith(valid_suffixes):
#             file_path = os.path.join(split_dir, filename)
#             data_dicts.append({"image": file_path}) 
#     set_determinism(seed=0)

#     train_transforms = Compose([
#         LoadImaged(keys=["image"]), 
#         Resized(keys=["image"], spatial_size=resize_size), 
#         EnsureChannelFirstd(keys=["image"]), 
#         ScaleIntensityd(keys=["image"], minv=-1, maxv=1),
#         ToTensord(keys=["image"]), 
#     ])
        
#     if split == "train":
#         train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=1.0, num_workers=0)
#     else:
#         train_ds = Dataset(data=data_dicts, transform=train_transforms)
#     shuffle = False if split == "test" else True
#     train_dl = DataLoader(train_ds, batch_size=1, num_workers=4, shuffle=shuffle)
#     return train_dl


import os
import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader

# --- 自定义 Dataset 类 ---
class CustomImageDataset(Dataset):
    
    def __init__(self, image_paths, resize_size, is_train=True):

        self.image_paths = image_paths
        self.resize_size = resize_size
        self.is_train = is_train

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"无法读取图像: {img_path}")
        image = cv2.resize(image, (self.resize_size[1], self.resize_size[0]), interpolation=cv2.INTER_LINEAR)
        image = np.expand_dims(image, axis=0)

        image = image.astype(np.float32) / 255.0
        image = (image * 2) - 1.0
        image_tensor = torch.from_numpy(image)
        return {"image": image_tensor}

def prepare_dataset(data_path, resize_size, split="train"):

    if split == "train":
        split_dir = os.path.join(data_path, "train/t2")
    else:
        split_dir = os.path.join(data_path, "test/t2")

    valid_suffixes = (".png", ".jpg", ".jpeg")
    image_paths = []
    for filename in os.listdir(split_dir):
        if filename.lower().endswith(valid_suffixes):
            file_path = Path(os.path.join(split_dir, filename))
            image_paths.append(file_path)

    torch.manual_seed(0)
    np.random.seed(0)
    
    dataset = CustomImageDataset(
        image_paths=image_paths,
        resize_size=resize_size,
        is_train=(split == "train")
    )

    shuffle = (split == "train")
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=shuffle,
        num_workers=8,
        pin_memory=True  
    )

    return dataloader