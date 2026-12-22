import numpy as np
import os, shutil
import warnings, itertools, functools

from collections import OrderedDict
from argparse import ArgumentParser
from skimage import io as io, transform as tfm

import matplotlib as mpl, matplotlib.pyplot as plt
mpl.rcParams["figure.figsize"] = (8, 4)
mpl.rcParams["axes.grid"     ] = False

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from torch.nn import Conv2d as Conv, ConvTranspose2d as Deconv,  ReLU as Relu
from torch.nn import InstanceNorm2d as InstanceNorm, BatchNorm2d as BatchNorm
from torch.utils.tensorboard import SummaryWriter,  FileWriter,  RecordWriter
from torch.utils.data import Dataset, DataLoader, ConcatDataset, random_split

import torchvision
import torchvision.utils as utils
import torchvision.transforms as T
import torchvision.models as models

import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor, Callback, ModelCheckpoint
pl.seed_everything(42)
warnings.simplefilter("ignore")

# 关键：开启确定性模式，但对不支持的操作仅警告（不报错）
torch.use_deterministic_algorithms(True, warn_only=True)
# 可选：设置 CUDA 随机种子（进一步保证结果可复现）
torch.cuda.manual_seed_all(42)


class Resize(object):
    def __init__(self, image_size: (int, tuple) = 256):
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        elif isinstance(image_size, tuple):
            self.image_size = image_size
        else:
            raise ValueError("Unknown DataType of the parameter image_size found!!")

    def __call__(self, sample):
        A, B = sample['image_T1'], sample['image_T2']
        A = tfm.resize(A, output_shape=self.image_size)
        B = tfm.resize(B, output_shape=self.image_size)
        A = np.clip(A, a_min=0., a_max=1.)
        B = np.clip(B, a_min=0., a_max=1.)
        return {'image_T1': A, 'image_T2': B}


class RandomCrop(object):
    def __init__(self, image_size: (int, tuple) = 256):
        if isinstance(image_size, int):
            self.image_size = (image_size, image_size)
        elif isinstance(image_size, tuple):
            self.image_size = image_size
        else:
            raise ValueError("Unknown DataType of the parameter image_size found!!")

    def __call__(self, sample):
        A, B = sample['image_T1'], sample['image_T2']
        curr_height, curr_width = A.shape[0], A.shape[1]
        ht_diff = max(0, curr_height - self.image_size[0])
        wd_diff = max(0, curr_width - self.image_size[1])
        top = np.random.randint(low=0, high=ht_diff)
        lft = np.random.randint(low=0, high=wd_diff)
        A = A[top: top + self.image_size[0], lft: lft + self.image_size[1]]
        B = B[top: top + self.image_size[0], lft: lft + self.image_size[1]]
        return {'image_T1': A, 'image_T2': B}


class Random_Flip(object):
    def __call__(self, sample):
        A, B = sample['image_T1'], sample['image_T2']
        if np.random.uniform(low=0., high=1.0) > .5:
            A = np.fliplr(A)
            B = np.fliplr(B)
        return {'image_T1': A, 'image_T2': B}


class To_Tensor(object):
    def __call__(self, sample):
        A = sample['image_T1'].astype(float, copy=True)
        B = sample['image_T2'].astype(float, copy=True)
        if A.ndim == 2:
            A = np.expand_dims(A, axis=2)  # 从 (H, W) → (H, W, 1)
        if B.ndim == 2:
            B = np.expand_dims(B, axis=2)  # 从 (H, W) → (H, W, 1)
        # A = np.transpose(sample['image_T1'].astype(float, copy=True), (2, 0, 1))
        # B = np.transpose(sample['image_T2'].astype(float, copy=True), (2, 0, 1))
        A = np.transpose(A, (2, 0, 1))
        B = np.transpose(B, (2, 0, 1))
        A = torch.tensor(A, dtype=torch.float)
        B = torch.tensor(B, dtype=torch.float)
        return {'image_T1': A, 'image_T2': B}


class Normalize(object):
    def __init__(self, mean=[0.5], stdv=[0.5]):
        mean = torch.tensor(mean, dtype=torch.float)
        stdv = torch.tensor(stdv, dtype=torch.float)
        self.transforms = T.Normalize(mean=mean, std=stdv)

    def __call__(self, sample):
        A, B = sample['image_T1'], sample['image_T2']
        A = self.transforms(A)
        B = self.transforms(B)
        return {'image_T1': A, 'image_T2': B}


class CustomDataset(Dataset):
    def __init__(self, path: str = None, transforms=None, max_sz: int = 1000):
        super().__init__()
        self.transforms = T.Compose(transforms)

        import re

        def natural_sort_key(filename):
        # 将字符串中的数字部分转换为整数，非数字部分保留为字符串
           return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]

        # 读取本地A/B域文件（依赖本地目录结构）
        # file_names_A = sorted(os.listdir(os.path.join(path, 'image_T1')), key=lambda x: int(x[:-4]))
        file_names_A = sorted(os.listdir(os.path.join(path, 'image_T1')), key=natural_sort_key)
        self.file_names_A = [os.path.join(path, 'image_T1', file_name) for file_name in file_names_A]

        # file_names_B = sorted(os.listdir(os.path.join(path, 'image_T2')), key=lambda x: int(x[:-4]))
        file_names_B = sorted(os.listdir(os.path.join(path, 'image_T2')), key=natural_sort_key)
        self.file_names_B = [os.path.join(path, 'image_T2', file_name) for file_name in file_names_B]

        self.file_names_A = self.file_names_A[:max_sz]
        self.file_names_B = self.file_names_B[:max_sz]

    def __len__(self):
        return max(len(self.file_names_A), len(self.file_names_B))

    def __getitem__(self, idx):
        A = io.imread(self.file_names_A[idx % len(self.file_names_A)])
        B = io.imread(self.file_names_B[idx % len(self.file_names_B)])
        sample = self.transforms({'image_T1': A, 'image_T2': B})
        return sample
    
    


class DataModule(pl.LightningDataModule):
    """
    适配本地数据的Lightning DataModule
    无需下载/解压，直接读取本地已有的Train/Test数据
    要求本地数据目录结构如下（必须严格遵守）：
    local_data_root/
    ├─ Train/          # 训练数据
    │  ├─ A/           # A域训练图像（如风格A）
    │  └─ B/           # B域训练图像（如风格B）
    └─ Test/           # 测试数据
       ├─ A/           # A域测试图像
       └─ B/           # B域测试图像
    """

    def __init__(self, local_data_root: str, img_sz: int = 256, trn_batch_sz: int = 4, tst_batch_sz: int = 64):
        """
        参数说明：
            local_data_root: 本地数据集根目录（需包含Train/Test子目录）
            img_sz: 图像尺寸
            trn_batch_sz: 训练批次大小
            tst_batch_sz: 测试批次大小
        """
        super().__init__()

        # 本地数据核心路径（固定映射Train/Test目录）
        self.local_data_root = local_data_root
        self.trn_dir = os.path.join(self.local_data_root, "train")  # 训练数据路径
        self.tst_dir = os.path.join(self.local_data_root, "test")   # 测试数据路径

        # 保留原数据增强流水线（不变）
        self.trn_batch_sz = trn_batch_sz
        self.tst_batch_sz = tst_batch_sz
        jitter_sz = int(img_sz * 1.120)
        self.tst_tfms = [Resize(img_sz), To_Tensor(), Normalize()]
        self.trn_tfms = [Resize(jitter_sz), RandomCrop(img_sz), Random_Flip(), To_Tensor(), Normalize()]

    def prepare_data(self):
        """
        仅检查本地数据目录结构是否符合要求，不进行任何下载/解压操作
        """
        # 1. 检查根目录是否存在
        if not os.path.exists(self.local_data_root):
            raise FileNotFoundError(
                f"本地数据根目录不存在：{self.local_data_root}\n"
                f"请确保路径正确，且目录结构符合要求（见类注释）"
            )

        # 2. 检查所有必要子目录是否存在
        required_dirs = [
            self.trn_dir, os.path.join(self.trn_dir, "image_T1"), os.path.join(self.trn_dir, "image_T2"),
            self.tst_dir, os.path.join(self.tst_dir, "image_T1"), os.path.join(self.tst_dir, "image_T2")
        ]
        for dir_path in required_dirs:
            if not os.path.exists(dir_path):
                raise FileNotFoundError(
                    f"缺少必要子目录：{dir_path}\n"
                    f"请按以下结构创建目录：\n"
                    f"{self.local_data_root}/\n"
                    f"├─ Train/\n"
                    f"│  ├─ A/\n"
                    f"│  └─ B/\n"
                    f"└─ Test/\n"
                    f"   ├─ A/\n"
                    f"   └─ B/"
                )

        # 3. 检查每个目录是否有数据文件（避免空目录）
        # for dir_path in required_dirs:
        #     file_list = os.listdir(dir_path)
        #     if len(file_list) == 0:
        #         raise ValueError(f"目录 {dir_path} 为空！请放入对应的数据文件（如.jpg/.png）")
        #     # 可选：检查文件格式（确保是图像文件）
        #     valid_suffix = (".jpg", ".jpeg", ".png", ".bmp")
        #     if not any(file.lower().endswith(valid_suffix) for file in file_list):
        #         raise ValueError(f"目录 {dir_path} 中无有效图像文件！仅支持 {valid_suffix} 格式")

        # 4. 打印数据统计信息（确认加载正常）
        print(f"✅ 本地数据集检查通过！数据根目录：{self.local_data_root}")
        print(f"📊 数据统计：")
        print(f"   - 训练集A域：{len(os.listdir(os.path.join(self.trn_dir, 'image_T1')))} 张")
        print(f"   - 训练集B域：{len(os.listdir(os.path.join(self.trn_dir, 'image_T2')))} 张")
        print(f"   - 测试集A域：{len(os.listdir(os.path.join(self.tst_dir, 'image_T1')))} 张")
        print(f"   - 测试集B域：{len(os.listdir(os.path.join(self.tst_dir, 'image_T2')))} 张")

    def setup(self, stage: str = None):
        """
        初始化训练/验证/测试数据集（直接读取本地目录）
        """
        if stage == 'fit' or stage is None:
            # 训练集划分（9:1 训练→验证）
            train_dataset = CustomDataset(path=self.trn_dir, transforms=self.trn_tfms)
            train_sz = int(len(train_dataset) * 0.9)
            valid_sz = len(train_dataset) - train_sz
            self.train, self.valid = random_split(train_dataset, [train_sz, valid_sz])
            print(f"🔧 数据集初始化完成：训练集 {train_sz} 张，验证集 {valid_sz} 张")

        if stage == 'test' or stage is None:
            self.test = CustomDataset(path=self.tst_dir, transforms=self.tst_tfms)
            print(f"🔧 测试集初始化完成：{len(self.test)} 张")

    def train_dataloader(self):
        return DataLoader(self.train, batch_size=self.trn_batch_sz, shuffle=True, num_workers=16, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.valid, batch_size=self.tst_batch_sz, shuffle=False, num_workers=16, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test, batch_size=self.tst_batch_sz, shuffle=False, num_workers=16, pin_memory=True)


def show_image(image):
    plt.imshow(np.transpose((image + 1) / 2, (1, 2, 0)))

def get_random_sample(dataset):
    return dataset[np.random.randint(0, len(dataset))]


############################################################################################################################################################
# 主程序：使用本地数据初始化，跳过下载
############################################################################################################################################################

# -------------------------- 本地数据配置（请务必修改为你的实际路径） --------------------------
img_sz = 512
# 替换为你的本地数据根目录（需符合 Train/A、Train/B、Test/A、Test/B 结构）
LOCAL_DATA_ROOT = "/disk/cx/Unpaired-Medical-SynDiff/BraTSUnpaired2018"  # 示例："./my_cyclegan_data/"

# -------------------------- 初始化数据模块 --------------------------
# 无需URL，直接传入本地数据根目录
datamodule = DataModule(
    local_data_root=LOCAL_DATA_ROOT,
    trn_batch_sz=1,    # 可根据显存调整批次大小
    tst_batch_sz=64,
    img_sz=img_sz
)

# 检查本地数据目录结构并初始化数据集
datamodule.prepare_data()
datamodule.setup("fit")  # 初始化训练/验证集


# -------------------------- 可视化本地数据样本（验证加载是否正常） --------------------------
print(f"\n📸 训练集随机样本可视化：")
sample = get_random_sample(datamodule.train)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1); plt.title("Domain A (Train)"); show_image(sample['image_T1'])
plt.subplot(1, 2, 2); plt.title("Domain B (Train)"); show_image(sample['image_T2'])
plt.tight_layout(); plt.show()

print(f"\n📸 验证集随机样本可视化：")
sample = get_random_sample(datamodule.valid)
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1); plt.title("Domain A (Valid)"); show_image(sample['image_T1'])
plt.subplot(1, 2, 2); plt.title("Domain B (Valid)"); show_image(sample['image_T2'])
plt.tight_layout(); plt.show()


############################################################################################################################################################
# 以下模型结构、训练逻辑等部分完全不变，直接保留原代码
############################################################################################################################################################

class ResBlock(nn.Module):
    def __init__(self, in_channels: int, apply_dp: bool = True):
        super().__init__()
        conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1)
        layers = [nn.ReflectionPad2d(1), conv, nn.InstanceNorm2d(in_channels), nn.ReLU(True)]
        if apply_dp:
            layers += [nn.Dropout(0.5)]
        conv = nn.Conv2d(in_channels=in_channels, out_channels=in_channels, kernel_size=3, stride=1)
        layers += [nn.ReflectionPad2d(1), conv, nn.InstanceNorm2d(in_channels)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)


class Generator(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 64, apply_dp: bool = True):
        super().__init__()
        f = 1
        nb_downsampling = 2
        nb_resblks = 6 if img_sz == 128 else 9

        conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=7, stride=1)
        self.layers = [nn.ReflectionPad2d(3), conv, nn.InstanceNorm2d(out_channels), nn.ReLU(True)]

        for i in range(nb_downsampling):
            conv = nn.Conv2d(out_channels * f, out_channels * 2 * f, kernel_size=3, stride=2, padding=1)
            self.layers += [conv, nn.InstanceNorm2d(out_channels * 2 * f), nn.ReLU(True)]
            f *= 2

        for i in range(nb_resblks):
            self.layers += [ResBlock(in_channels=out_channels * f, apply_dp=apply_dp)]

        for i in range(nb_downsampling):
            conv = nn.ConvTranspose2d(out_channels * f, out_channels * (f // 2), 3, 2, padding=1, output_padding=1)
            self.layers += [conv, nn.InstanceNorm2d(out_channels * (f // 2)), nn.ReLU(True)]
            f = f // 2

        conv = nn.Conv2d(in_channels=out_channels, out_channels=in_channels, kernel_size=7, stride=1)
        self.layers += [nn.ReflectionPad2d(3), conv, nn.Tanh()]
        self.net = nn.Sequential(*self.layers)

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, in_channels: int = 3, out_channels: int = 64, nb_layers: int = 3):
        super().__init__()
        in_f = 1
        out_f = 2

        conv = nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1)
        self.layers = [conv, nn.LeakyReLU(0.2, True)]

        for idx in range(1, nb_layers):
            conv = nn.Conv2d(out_channels * in_f, out_channels * out_f, kernel_size=4, stride=2, padding=1)
            self.layers += [conv, nn.InstanceNorm2d(out_channels * out_f), nn.LeakyReLU(0.2, True)]
            in_f = out_f
            out_f *= 2

        out_f = min(2 ** nb_layers, 8)
        conv = nn.Conv2d(out_channels * in_f, out_channels * out_f, kernel_size=4, stride=1, padding=1)
        self.layers += [conv, nn.InstanceNorm2d(out_channels * out_f), nn.LeakyReLU(0.2, True)]

        conv = nn.Conv2d(out_channels * out_f, out_channels=1, kernel_size=4, stride=1, padding=1)
        self.layers += [conv]
        self.net = nn.Sequential(*self.layers)

    def forward(self, x):
        return self.net(x)


class Initializer:
    def __init__(self, init_type: str = 'normal', init_gain: float = 0.02):
        self.init_type = init_type
        self.init_gain = init_gain

    def init_module(self, m):
        cls_name = m.__class__.__name__
        if hasattr(m, 'weight') and (cls_name.find('Conv') != -1 or cls_name.find('Linear') != -1):
            if self.init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif self.init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=self.init_gain)
            elif self.init_type == 'normal':
                nn.init.normal_(m.weight.data, mean=0, std=self.init_gain)
            else:
                raise ValueError('Initialization not found!!')
            if m.bias is not None:
                nn.init.constant_(m.bias.data, val=0)

        if hasattr(m, 'weight') and cls_name.find('BatchNorm2d') != -1:
            nn.init.normal_(m.weight.data, mean=1.0, std=self.init_gain)
            nn.init.constant_(m.bias.data, val=0)

    def __call__(self, net):
        net.apply(self.init_module)
        return net


class ImagePool:
    def __init__(self, pool_sz: int = 50):
        self.nb_images = 0
        self.image_pool = []
        self.pool_sz = pool_sz

    def push_and_pop(self, images):
        images_to_return = []
        for image in images:
            image = torch.unsqueeze(image, 0)
            if self.nb_images < self.pool_sz:
                self.image_pool.append(image)
                images_to_return.append(image)
                self.nb_images += 1
            else:
                if np.random.uniform(0, 1) > 0.5:
                    rand_int = np.random.randint(0, self.pool_sz)
                    temp_img = self.image_pool[rand_int].clone()
                    self.image_pool[rand_int] = image
                    images_to_return.append(temp_img)
                else:
                    images_to_return.append(image)
        return torch.cat(images_to_return, 0)


class Loss:
    def __init__(self, loss_type: str = 'MSE', lambda_: int = 10):
        self.loss = nn.MSELoss() if loss_type == 'MSE' else nn.BCEWithLogitsLoss()
        self.lambda_ = lambda_

    def get_dis_loss(self, dis_pred_real_data, dis_pred_fake_data):
        dis_tar_real_data = torch.ones_like(dis_pred_real_data, requires_grad=False)
        dis_tar_fake_data = torch.zeros_like(dis_pred_fake_data, requires_grad=False)
        loss_real_data = self.loss(dis_pred_real_data, dis_tar_real_data)
        loss_fake_data = self.loss(dis_pred_fake_data, dis_tar_fake_data)
        return (loss_real_data + loss_fake_data) * 0.5

    def get_gen_gan_loss(self, dis_pred_fake_data):
        gen_tar_fake_data = torch.ones_like(dis_pred_fake_data, requires_grad=False)
        return self.loss(dis_pred_fake_data, gen_tar_fake_data)

    def get_gen_cyc_loss(self, real_data, cyc_data):
        return torch.nn.L1Loss()(real_data, cyc_data) * self.lambda_

    def get_gen_idt_loss(self, real_data, idt_data):
        return torch.nn.L1Loss()(real_data, idt_data) * self.lambda_ * 0.5

    def get_gen_loss(self, real_A, real_B, cyc_A, cyc_B, idt_A, idt_B, d_A_pred_fake_data, d_B_pred_fake_data):
        cyc_loss_A = self.get_gen_cyc_loss(real_A, cyc_A)
        cyc_loss_B = self.get_gen_cyc_loss(real_B, cyc_B)
        tot_cyc_loss = cyc_loss_A + cyc_loss_B

        g_A2B_gan_loss = self.get_gen_gan_loss(d_B_pred_fake_data)
        g_B2A_gan_loss = self.get_gen_gan_loss(d_A_pred_fake_data)

        g_B2A_idt_loss = self.get_gen_idt_loss(real_A, idt_A)
        g_A2B_idt_loss = self.get_gen_idt_loss(real_B, idt_B)

        g_A2B_loss = g_A2B_gan_loss + g_A2B_idt_loss + tot_cyc_loss
        g_B2A_loss = g_B2A_gan_loss + g_B2A_idt_loss + tot_cyc_loss
        g_tot_loss = g_A2B_loss + g_B2A_loss - tot_cyc_loss

        return g_A2B_loss, g_B2A_loss, g_tot_loss


class CycleGAN(pl.LightningModule):
    def __init__(self, d_lr: float = 2e-4, g_lr: float = 2e-4, beta_1: float = 0.5, beta_2: float = 0.999,
                 epoch_decay: int = 200):
        super().__init__()
        self.d_lr = d_lr
        self.g_lr = g_lr
        self.beta_1 = beta_1
        self.beta_2 = beta_2
        self.epoch_decay = epoch_decay

        self.fake_pool_A = ImagePool(pool_sz=50)
        self.fake_pool_B = ImagePool(pool_sz=50)

        self.loss = Loss(loss_type='MSE', lambda_=10)
        init = Initializer(init_type='normal', init_gain=0.02)

        self.d_A = init(Discriminator(in_channels=1, out_channels=64, nb_layers=3))
        self.d_B = init(Discriminator(in_channels=1, out_channels=64, nb_layers=3))
        self.g_A2B = init(Generator(in_channels=1, out_channels=64, apply_dp=False))
        self.g_B2A = init(Generator(in_channels=1, out_channels=64, apply_dp=False))

        self.d_A_params = self.d_A.parameters()
        self.d_B_params = self.d_B.parameters()
        self.g_params = itertools.chain([*self.g_A2B.parameters(), *self.g_B2A.parameters()])

        self.example_input_array = [torch.rand(1, 1, img_sz, img_sz, device=self.device),
                                    torch.rand(1, 1, img_sz, img_sz, device=self.device)]
        # 关键1：禁用自动优化（多优化器必须手动优化）
        self.automatic_optimization = False
    
    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            for param in net.parameters():
                param.requires_grad = requires_grad

    def forward(self, real_A, real_B):
        fake_B = self.g_A2B(real_A)
        fake_A = self.g_B2A(real_B)
        return fake_B, fake_A

    def forward_gen(self, real_A, real_B, fake_A, fake_B):
        cyc_A = self.g_B2A(fake_B)
        idt_A = self.g_B2A(real_A)
        cyc_B = self.g_A2B(fake_A)
        idt_B = self.g_A2B(real_B)
        return cyc_A, idt_A, cyc_B, idt_B

    @staticmethod
    def forward_dis(dis, real_data, fake_data):
        pred_real_data = dis(real_data)
        pred_fake_data = dis(fake_data)
        return pred_real_data, pred_fake_data

    # def training_step(self, batch, batch_idx, optimizer_idx):
    #     real_A, real_B = batch['image_T1'], batch['image_T2']
    #     fake_B, fake_A = self(real_A, real_B)
    #     # 关键2：手动获取3个优化器（顺序与configure_optimizers返回一致）
    #     g_opt, d_A_opt, d_B_opt = self.optimizers()

    #     # -------------------------- 1. 训练生成器（冻结判别器）--------------------------
    #     self.set_requires_grad([self.d_A, self.d_B], requires_grad = False)  # 冻结判别器
    #     g_opt.zero_grad()  # 梯度清零

    #     # 计算生成器损失
    #     cyc_A, idt_A, cyc_B, idt_B = self.forward_gen(real_A, real_B, fake_A, fake_B)
    #     d_A_pred_fake_data = self.d_A(fake_A)
    #     d_B_pred_fake_data = self.d_B(fake_B)
    #     g_A2B_loss, g_B2A_loss, g_tot_loss = self.loss.get_gen_loss(
    #         real_A, real_B, cyc_A, cyc_B, idt_A, idt_B, d_A_pred_fake_data, d_B_pred_fake_data
    #     )

    #     # 手动反向传播 + 参数更新
    #     self.manual_backward(g_tot_loss)  # 反向传播
    #     g_opt.step()  # 更新生成器参数

    #     if optimizer_idx == 0:
    #         cyc_A, idt_A, cyc_B, idt_B = self.forward_gen(real_A, real_B, fake_A, fake_B)
    #         self.set_requires_grad([self.d_A, self.d_B], requires_grad=False)
    #         d_A_pred_fake_data = self.d_A(fake_A)
    #         d_B_pred_fake_data = self.d_B(fake_B)

    #         g_A2B_loss, g_B2A_loss, g_tot_loss = self.loss.get_gen_loss(real_A, real_B, cyc_A, cyc_B, idt_A, idt_B,
    #                                                                     d_A_pred_fake_data, d_B_pred_fake_data)
    #         self.log_dict({
    #             'g_tot_train_loss': g_tot_loss,
    #             'g_A2B_train_loss': g_A2B_loss,
    #             'g_B2A_train_loss': g_B2A_loss
    #         }, on_step=True, on_epoch=True, prog_bar=True, logger=True)
    #         return g_tot_loss

    #     if optimizer_idx == 1:
    #         self.set_requires_grad([self.d_A], requires_grad=True)
    #         fake_A = self.fake_pool_A.push_and_pop(fake_A)
    #         d_A_pred_real_data, d_A_pred_fake_data = self.forward_dis(self.d_A, real_A, fake_A.detach())
    #         d_A_loss = self.loss.get_dis_loss(d_A_pred_real_data, d_A_pred_fake_data)
    #         self.log("d_A_train_loss", d_A_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
    #         return d_A_loss

    #     if optimizer_idx == 2:
    #         self.set_requires_grad([self.d_B], requires_grad=True)
    #         fake_B = self.fake_pool_B.push_and_pop(fake_B)
    #         d_B_pred_real_data, d_B_pred_fake_data = self.forward_dis(self.d_B, real_B, fake_B.detach())
    #         d_B_loss = self.loss.get_dis_loss(d_B_pred_real_data, d_B_pred_fake_data)
    #         self.log("d_B_train_loss", d_B_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
    #         return d_B_loss
    def training_step(self, batch, batch_idx):
        """
        手动优化逻辑：按“生成器 → 判别器A → 判别器B”的顺序训练
        """
        real_A, real_B = batch['image_T1'], batch['image_T2']
        fake_B, fake_A = self(real_A, real_B)

        # 关键2：手动获取3个优化器（顺序与configure_optimizers返回一致）
        g_opt, d_A_opt, d_B_opt = self.optimizers()

        # -------------------------- 1. 训练生成器（冻结判别器）--------------------------
        self.set_requires_grad([self.d_A, self.d_B], requires_grad = False)  # 冻结判别器
        g_opt.zero_grad()  # 梯度清零

        # 计算生成器损失
        cyc_A, idt_A, cyc_B, idt_B = self.forward_gen(real_A, real_B, fake_A, fake_B)
        d_A_pred_fake_data = self.d_A(fake_A)
        d_B_pred_fake_data = self.d_B(fake_B)
        g_A2B_loss, g_B2A_loss, g_tot_loss = self.loss.get_gen_loss(
            real_A, real_B, cyc_A, cyc_B, idt_A, idt_B, d_A_pred_fake_data, d_B_pred_fake_data
        )

        # 手动反向传播 + 参数更新
        self.manual_backward(g_tot_loss)  # 反向传播
        g_opt.step()  # 更新生成器参数

        # 记录生成器损失
        self.log_dict({
            'g_tot_train_loss': g_tot_loss,
            'g_A2B_train_loss': g_A2B_loss,
            'g_B2A_train_loss': g_B2A_loss
        }, on_step = True, on_epoch = True, prog_bar = True, logger = True)

        # -------------------------- 2. 训练判别器A（解冻判别器A）--------------------------
        self.set_requires_grad([self.d_A], requires_grad = True)  # 解冻d_A
        d_A_opt.zero_grad()  # 梯度清零

        # 计算判别器A损失（用图像池的假数据）
        fake_A_pool = self.fake_pool_A.push_and_pop(fake_A)
        d_A_pred_real, d_A_pred_fake = self.forward_dis(self.d_A, real_A, fake_A_pool.detach())
        d_A_loss = self.loss.get_dis_loss(d_A_pred_real, d_A_pred_fake)

        # 手动反向传播 + 参数更新
        self.manual_backward(d_A_loss)  # 反向传播
        d_A_opt.step()  # 更新d_A参数

        # 记录判别器A损失
        self.log("d_A_train_loss", d_A_loss, on_step = True, on_epoch = True, prog_bar = True, logger = True)

        # -------------------------- 3. 训练判别器B（解冻判别器B）--------------------------
        self.set_requires_grad([self.d_B], requires_grad = True)  # 解冻d_B
        d_B_opt.zero_grad()  # 梯度清零

        # 计算判别器B损失（用图像池的假数据）
        fake_B_pool = self.fake_pool_B.push_and_pop(fake_B)
        d_B_pred_real, d_B_pred_fake = self.forward_dis(self.d_B, real_B, fake_B_pool.detach())
        d_B_loss = self.loss.get_dis_loss(d_B_pred_real, d_B_pred_fake)

        # 手动反向传播 + 参数更新
        self.manual_backward(d_B_loss)  # 反向传播
        d_B_opt.step()  # 更新d_B参数

        # 记录判别器B损失
        self.log("d_B_train_loss", d_B_loss, on_step = True, on_epoch = True, prog_bar = True, logger = True)

    def shared_step(self, batch, stage: str = 'val'):
        grid_A = []
        grid_B = []
        real_A, real_B = batch['image_T1'], batch['image_T2']
        fake_B, fake_A = self(real_A, real_B)
        cyc_A, idt_A, cyc_B, idt_B = self.forward_gen(real_A, real_B, fake_A, fake_B)
        d_A_pred_real_data, d_A_pred_fake_data = self.forward_dis(self.d_A, real_A, fake_A)
        d_B_pred_real_data, d_B_pred_fake_data = self.forward_dis(self.d_B, real_B, fake_B)

        g_A2B_loss, g_B2A_loss, g_tot_loss = self.loss.get_gen_loss(real_A, real_B, cyc_A, cyc_B, idt_A, idt_B,
                                                                    d_A_pred_fake_data, d_B_pred_fake_data)
        d_A_loss = self.loss.get_dis_loss(d_A_pred_real_data, d_A_pred_fake_data)
        d_B_loss = self.loss.get_dis_loss(d_B_pred_real_data, d_B_pred_fake_data)

        self.log_dict({
            f'g_tot_{stage}_loss': g_tot_loss,
            f'g_A2B_{stage}_loss': g_A2B_loss,
            f'g_B2A_{stage}_loss': g_B2A_loss,
            f'd_A_{stage}_loss': d_A_loss,
            f'd_B_{stage}_loss': d_B_loss
        }, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        for i in range(12):
            rand_int = np.random.randint(0, len(real_A))
            tensor = torch.stack([real_A[rand_int], fake_B[rand_int], cyc_A[rand_int],
                                  real_B[rand_int], fake_A[rand_int], cyc_B[rand_int]])
            tensor = (tensor + 1) / 2
            grid_A.append(tensor[:3])
            grid_B.append(tensor[3:])

        grid_A = torchvision.utils.make_grid(torch.cat(grid_A, 0), nrow=6)
        grid_B = torchvision.utils.make_grid(torch.cat(grid_B, 0), nrow=6)
        self.logger.experiment.add_image('Grid_A', grid_A, self.current_epoch, dataformats="CHW")
        self.logger.experiment.add_image('Grid_B', grid_B, self.current_epoch, dataformats="CHW")

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, 'val')

    def test_step(self, batch, batch_idx):
        return self.shared_step(batch, 'test')

    def lr_lambda(self, epoch):
        fraction = (epoch - self.epoch_decay) / self.epoch_decay
        return 1 if epoch < self.epoch_decay else 1 - fraction
    def on_epoch_end(self):
        """
        关键3：手动更新学习率调度器（每个epoch结束后执行）
        """
        g_sch, d_A_sch, d_B_sch = self.lr_schedulers()
        g_sch.step()
        d_A_sch.step()
        d_B_sch.step()

    def configure_optimizers(self):
        g_opt = torch.optim.Adam(self.g_params, lr=self.g_lr, betas=(self.beta_1, self.beta_2))
        d_A_opt = torch.optim.Adam(self.d_A_params, lr=self.d_lr, betas=(self.beta_1, self.beta_2))
        d_B_opt = torch.optim.Adam(self.d_B_params, lr=self.d_lr, betas=(self.beta_1, self.beta_2))

        g_sch = optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=self.lr_lambda)
        d_A_sch = optim.lr_scheduler.LambdaLR(d_A_opt, lr_lambda=self.lr_lambda)
        d_B_sch = optim.lr_scheduler.LambdaLR(d_B_opt, lr_lambda=self.lr_lambda)

        return [g_opt, d_A_opt, d_B_opt], [g_sch, d_A_sch, d_B_sch]


############################################################################################################################################################
# 训练/测试控制（完全保留原逻辑，仅适配本地数据模块）
############################################################################################################################################################

TEST = True
TRAIN = True
RESTORE = False
resume_from_checkpoint = None if TRAIN else "path/to/checkpoints/"  # 断点续训路径（按需修改）


if TRAIN or RESTORE:
    epochs = 200
    epoch_decay = epochs // 2

    model = CycleGAN(epoch_decay=epoch_decay)
    tb_logger = pl_loggers.TensorBoardLogger('logs/', name="CycleGAN", log_graph=True)

    lr_logger = LearningRateMonitor(logging_interval='epoch')
    # checkpoint_callback = ModelCheckpoint(
    #     monitor="g_tot_val_loss",
    #     save_top_k=3,
    #     period=2,
    #     save_last=True,
    #     dirpath="checkpoints/"  # 模型保存路径（按需修改）
    # )
    # 修改后代码（适配 PyTorch Lightning 1.5+）
    checkpoint_callback = ModelCheckpoint(
        monitor="g_tot_val_loss",  # 监控的验证损失（保持不变）
        save_top_k=3,  # 保存损失最好的前3个模型（保持不变）
        every_n_epochs=2,  # 替代 period=2：每2个epoch保存一次
        save_last=True,  # 保存最后一个epoch的模型（保持不变）
        dirpath="pl_train_cyclegan-epoch{epoch:02d}-g_tot_val_loss{g_tot_val_loss:.2f}"  # 可选：指定检查点保存目录（建议添加，避免默认路径混乱）
    )

    callbacks = [lr_logger, checkpoint_callback]

    # 初始化训练器（根据GPU数量调整accelerator和gpus）
    trainer = pl.Trainer(
        accelerator='auto' if torch.cuda.device_count() > 1 else 'gpu',
        devices = [1],  # 使用所有可用GPU
        max_epochs=epochs,
        precision=16,  # 混合精度训练（节省显存）
        callbacks=callbacks,
        num_sanity_val_steps=1,
        logger=tb_logger,
        log_every_n_steps=25,
        profiler=None,
        # deterministic=True
    )

    # 开始训练（使用本地数据模块）
    trainer.fit(model, datamodule)


if TEST:
    # 初始化测试训练器
    trainer = pl.Trainer(devices=-1, precision=16, profiler=True)
    # 加载训练好的模型权重（务必修改为你的checkpoint路径）
    checkpoint_path = "/checkpoint.ckpt"  # 示例："./checkpoints/last.ckpt"

    # 加载模型并测试
    model = CycleGAN.load_from_checkpoint(checkpoint_path=checkpoint_path)
    model.freeze()  # 冻结模型参数（仅推理）

    # 初始化测试集
    datamodule.setup("test")
    test_dataloader = datamodule.test_dataloader()

    # 执行测试（结果将日志到TensorBoard）
    trainer.test(model, test_dataloaders=test_dataloader)
    print("📝 测试完成！请查看TensorBoard获取可视化结果")