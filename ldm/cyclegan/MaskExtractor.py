import numpy as np
from skimage import morphology, measure, io, util
from skimage.morphology import disk
from scipy import ndimage as ndi
import torch

class MaskExtractor:
    @staticmethod
    def normalize(img, min_, max_):
        """将图像线性归一化到 [0,1]（浮点）"""
        img = img.astype(np.float32)
        denom = (max_ - min_) if (max_ - min_) != 0 else 1.0
        out = (img - min_) / denom
        out = np.clip(out, 0.0, 1.0)
        return out

    @staticmethod
    def get_largest_cc(binary_mask):
        """返回二值图像中最大的连通域（布尔掩码），支持二维输入"""
        if binary_mask.dtype != bool:
            binary_mask = binary_mask.astype(bool)
        labeled = measure.label(binary_mask, connectivity=1)  # 4连通
        if labeled.max() == 0:
            return np.zeros_like(binary_mask, dtype=bool)
        # 计算每个标签的面积
        props = measure.regionprops(labeled)
        max_area = 0
        max_label = 0
        for p in props:
            if p.area > max_area:
                max_area = p.area
                max_label = p.label
        largest_cc = (labeled == max_label)
        return largest_cc

    @staticmethod
    def get_2d_mask_np(img_np, min_, max_, th, width):
        """处理单个numpy图像，返回粗掩码（float32，0.0/1.0）"""
        if max_ is None:
            max_ = float(img_np.max())
        # 裁剪并归一化
        img_clipped = np.clip(img_np, min_, max_)
        img_norm = MaskExtractor.normalize(img_clipped, min_, max_)
        img_uint8 = np.uint8(255.0 * img_norm)
        # 二值化
        mask = img_uint8 > th
        # 形态学操作
        selem = disk(1)
        mask_opened = morphology.binary_opening(mask, selem)
        # 去除小洞和小连通域
        filled = morphology.remove_small_holes(mask_opened, area_threshold=(width ** 2))
        cleaned = morphology.remove_small_objects(filled, min_size=(width ** 2))
        # 最大连通域
        largest_cc = MaskExtractor.get_largest_cc(cleaned)
        return largest_cc.astype(np.float32)

    @staticmethod
    def extract_coarse_mask(image_tensor, mask_min=0.0, mask_max=1.0, mask_th=50, mask_width=5):
        """
        从batch张量中提取粗掩码
        参数:
            image_tensor: (B, C, H, W)，值域[-1,1]
            mask_min/mask_max: 归一化范围
            mask_th: 二值化阈值（0-255）
            mask_width: 形态学操作尺度
        返回:
            mask_tensor: (B, 1, H, W)，值域0.0/1.0，与输入同设备
        """
        device = image_tensor.device
        B, C, H, W = image_tensor.shape

        # 张量转numpy（脱离计算图，移至CPU）
        img_np_batch = image_tensor.detach().cpu().numpy().transpose(0, 2, 3, 1)  # (B, H, W, C)

        masks_np = []
        for img_np in img_np_batch:
            # 单通道图像（你的数据是in_channels=1），直接取通道维度
            if C == 1:
                img_np_gray = img_np[..., 0]  # (H, W)
            else:
                # 若后续支持多通道，添加RGB转灰度逻辑
                img_np_gray = 0.299 * img_np[..., 0] + 0.587 * img_np[..., 1] + 0.114 * img_np[..., 2]
            
            # 张量值域[-1,1] → 转换为[0,1]（适配掩码算法）
            img_np_gray = (img_np_gray + 1.0) / 2.0
            # 提取掩码
            mask_np = MaskExtractor.get_2d_mask_np(
                img_np_gray,
                min_=mask_min,
                max_=mask_max,
                th=mask_th,
                width=mask_width
            )
            masks_np.append(mask_np)

        # numpy转张量（恢复设备）
        masks_np_batch = np.stack(masks_np, axis=0)  # (B, H, W)
        mask_tensor = torch.from_numpy(masks_np_batch).unsqueeze(1)  # (B, 1, H, W)
        return mask_tensor.to(device)
