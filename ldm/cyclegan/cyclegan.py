# ldm/cyclegan/cyclegan.py
import os
import numpy as np
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as utils
import lightning as pl
from lightning.pytorch.utilities.types import STEP_OUTPUT

from monai.transforms import SaveImage
import random

from .MaskExtractor import MaskExtractor
import cv2
import einops


class Self_Attn(nn.Module):
    """ Self attention Layer"""
    def __init__(self,in_dim,activation):
        super(Self_Attn,self).__init__()
        self.chanel_in = in_dim
        self.activation = activation
        
        self.query_conv = nn.Conv2d(in_channels = in_dim , out_channels = in_dim//8 , kernel_size= 1)
        self.key_conv = nn.Conv2d(in_channels = in_dim , out_channels = in_dim//8 , kernel_size= 1)
        self.value_conv = nn.Conv2d(in_channels = in_dim , out_channels = in_dim , kernel_size= 1)
        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax  = nn.Softmax(dim=-1) #
    def forward(self,x):
        
        m_batchsize,C,width ,height = x.size()
        proj_query  = self.query_conv(x).view(m_batchsize,-1,width*height).permute(0,2,1) # B X CX(N)
        proj_key =  self.key_conv(x).view(m_batchsize,-1,width*height) # B X C x (*W*H)
        energy =  torch.bmm(proj_query,proj_key) # transpose check
        attention = self.softmax(energy) # BX (N) X (N) 
        proj_value = self.value_conv(x).view(m_batchsize,-1,width*height) # B X C X N

        out = torch.bmm(proj_value,attention.permute(0,2,1) )
        out = out.view(m_batchsize,C,width,height)
        
        out = self.gamma*out + x
        return out,attention
    
class SelfAttentionWrapper(nn.Module):
   
    def __init__(self, in_dim):
        super(SelfAttentionWrapper, self).__init__()
        self.self_attn = Self_Attn(in_dim, activation=None)

    def forward(self, x):
        out, _ = self.self_attn(x)
        return out

class ResBlock(nn.Module):
    def __init__(self, in_channels, apply_dp=True):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3, 1),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(True)
        ]
        if apply_dp:
            layers += [nn.Dropout(0.5)]
        layers += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3, 1),
            nn.InstanceNorm2d(in_channels)
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)


class Generator(nn.Module):
    def __init__(self, in_channels=1, base_channels=64, img_size=512, apply_dp=False):
        super().__init__()
        self.img_size = img_size
        num_resblocks = 9 if img_size >= 256 else 6  # 大尺寸图像用更多残差块

        # 初始卷积
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, 7, 1),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(True)
        ]

        # 下采样（2次）
        channels = base_channels
        for _ in range(2):
            layers += [
                nn.Conv2d(channels, channels * 2, 3, 2, 1),
                nn.InstanceNorm2d(channels * 2),
                nn.ReLU(True)
            ]
            channels *= 2

        # 残差块
        for _ in range(num_resblocks):
            layers += [ResBlock(channels, apply_dp)]

        # 上采样（2次）
        for _ in range(2):
            layers += [
                nn.ConvTranspose2d(channels, channels // 2, 3, 2, 1, 1),
                nn.InstanceNorm2d(channels // 2),
                nn.ReLU(True)
            ]
            channels //= 2

        # 输出层
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(channels, in_channels, 7, 1),
            nn.Tanh()
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class AttnGenerator(nn.Module):
    def __init__(self, in_channels=1, base_channels=64, img_size=512, apply_dp=False):
        super().__init__()
        self.img_size = img_size
        num_resblocks = 9 if img_size >= 256 else 6  # 大尺寸图像用更多残差块

        # 初始卷积
        layers = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, base_channels, 7, 1),
            nn.InstanceNorm2d(base_channels),
            nn.ReLU(True)
        ]

        # 下采样（2次）
        channels = base_channels
        for _ in range(2):
            layers += [
                nn.Conv2d(channels, channels * 2, 3, 2, 1),
                nn.InstanceNorm2d(channels * 2),
                nn.ReLU(True)
            ]
            channels *= 2

        # 在残差块之前加入第一个自注意力模块
        layers.append(SelfAttentionWrapper(channels))

        # 残差块
        for _ in range(num_resblocks):
            layers += [ResBlock(channels, apply_dp)]
        
        # 在残差块之前加入第二个自注意力模块
        # layers.append(SelfAttentionWrapper(channels))

        # 上采样（2次）
        for _ in range(2):
            layers += [
                nn.ConvTranspose2d(channels, channels // 2, 3, 2, 1, 1),
                nn.InstanceNorm2d(channels // 2),
                nn.ReLU(True)
            ]
            channels //= 2

        # 输出层
        layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(channels, in_channels, 7, 1),
            nn.Tanh()
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    def __init__(self, in_channels=1, base_channels=64, num_layers=3):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, base_channels, 4, 2, 1),
            nn.LeakyReLU(0.2, True)
        ]

        channels = base_channels
        for i in range(1, num_layers):
            layers += [
                nn.Conv2d(channels, channels * 2, 4, 2, 1),
                nn.InstanceNorm2d(channels * 2),
                nn.LeakyReLU(0.2, True)
            ]
            channels *= 2

        # 最后一层不使用下采样
        layers += [
            nn.Conv2d(channels, channels * 2, 4, 1, 1),
            nn.InstanceNorm2d(channels * 2),
            nn.LeakyReLU(0.2, True)
        ]
        layers += [nn.Conv2d(channels * 2, 1, 4, 1, 1)]  # 输出得分图
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

class AttnDiscriminator(nn.Module):
    def __init__(self, in_channels=1, base_channels=64, num_layers=3):
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, base_channels, 4, 2, 1),
            nn.LeakyReLU(0.2, True)
        ]

        channels = base_channels
        for i in range(1, num_layers):
            layers += [
                nn.Conv2d(channels, channels * 2, 4, 2, 1),
                nn.InstanceNorm2d(channels * 2),
                nn.LeakyReLU(0.2, True)
            ]
            channels *= 2
        # 加入自注意力模块
        layers.append(SelfAttentionWrapper(channels))

        # 最后一层不使用下采样
        layers += [
            nn.Conv2d(channels, channels * 2, 4, 1, 1),
            nn.InstanceNorm2d(channels * 2),
            nn.LeakyReLU(0.2, True)
        ]
        layers += [nn.Conv2d(channels * 2, 1, 4, 1, 1)]  # 输出得分图
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# -------------------------- 辅助工具 --------------------------
class ImagePool:
    def __init__(self, pool_size=50):
        self.pool = []
        self.pool_size = pool_size

    def push_and_pop(self, images):
        out = []
        for img in images:
            img = torch.unsqueeze(img, 0)
            if len(self.pool) < self.pool_size:
                self.pool.append(img)
                out.append(img)
            else:
                if np.random.random() > 0.5:
                    idx = np.random.randint(0, self.pool_size)
                    out.append(self.pool[idx])
                    self.pool[idx] = img
                else:
                    out.append(img)
        return torch.cat(out, 0)


# -------------------------- CycleGAN主模型 --------------------------
class CycleGAN(pl.LightningModule):
    def __init__(self, save_path, in_channels=1, base_channels=64, img_size=512,
                 g_lr=2e-4, d_lr=2e-4, beta1=0.5, beta2=0.999,
                 lambda_cycle=100.0, lambda_idt=5.0, epoch_decay=100, **kwargs): 
        super().__init__()
        self.save_hyperparameters()
        self.save_path = save_path  # 模型保存路径
        self.root_path = save_path
        os.makedirs(save_path, exist_ok=True)

        # 网络初始化
        self.gen_A2B = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.gen_B2A = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.dis_A = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )
        self.dis_B = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )

        # 辅助组件
        self.fake_A_pool = ImagePool()
        self.fake_B_pool = ImagePool()
        self.criterion_gan = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_idt = nn.L1Loss()
        self.criterion_mask = nn.L1Loss()  # 掩码损失函数

        # 禁用自动优化（多优化器需要手动控制）
        self.automatic_optimization = False
    
    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def forward(self, x, direction="A2B"):
        """推理接口：A→B或B→A"""
        if direction == "A2B":
            return self.gen_A2B(x)
        else:
            return self.gen_B2A(x)

    def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['t1']
        real_B = batch['t2']
        g_opt, d_opt_A, d_opt_B = self.optimizers()  # 手动获取优化器

        # -------------------------- 训练生成器 --------------------------
        self.set_requires_grad([self.dis_A, self.dis_B], False)  # 冻结判别器
        g_opt.zero_grad()

        # 生成假样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)

        # 循环一致性
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 身份映射（可选）
        idt_A = self.gen_B2A(real_A)
        idt_B = self.gen_A2B(real_B)

        # GAN损失
        pred_fake_B = self.dis_B(fake_B)
        pred_fake_A = self.dis_A(fake_A)
        loss_gan_A2B = self.criterion_gan(pred_fake_B, torch.ones_like(pred_fake_B))
        loss_gan_B2A = self.criterion_gan(pred_fake_A, torch.ones_like(pred_fake_A))
        loss_gan = (loss_gan_A2B + loss_gan_B2A) * 0.5

        # 循环损失
        loss_cycle_A = self.criterion_cycle(real_A, rec_A) * self.hparams.lambda_cycle
        loss_cycle_B = self.criterion_cycle(real_B, rec_B) * self.hparams.lambda_cycle
        loss_cycle = (loss_cycle_A + loss_cycle_B) * 0.5

        # 身份损失
        loss_idt_A = self.criterion_idt(real_A, idt_A) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt_B = self.criterion_idt(real_B, idt_B) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt = (loss_idt_A + loss_idt_B) * 0.5

        # 总生成器损失
        loss_gen = loss_gan + loss_cycle + loss_idt
        self.manual_backward(loss_gen)  # 手动反向传播
        g_opt.step()

        # 日志
        self.log('train/g_loss', loss_gen, prog_bar=True, sync_dist=True)
        self.log('train/g_gan', loss_gan, sync_dist=True)
        self.log('train/g_cycle', loss_cycle, sync_dist=True)

        # -------------------------- 训练判别器A --------------------------
        self.set_requires_grad(self.dis_A, True)
        d_opt_A.zero_grad()

        # 真实样本损失
        pred_real_A = self.dis_A(real_A)
        loss_dis_real_A = self.criterion_gan(pred_real_A, torch.ones_like(pred_real_A))

        # 假样本损失（用图像池）
        fake_A = self.fake_A_pool.push_and_pop(fake_A.detach())
        pred_fake_A = self.dis_A(fake_A)
        loss_dis_fake_A = self.criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A))

        # 总判别器A损失
        loss_dis_A = (loss_dis_real_A + loss_dis_fake_A) * 0.5
        self.manual_backward(loss_dis_A)
        d_opt_A.step()

        self.log('train/d_A_loss', loss_dis_A, prog_bar=True, sync_dist=True)

        # -------------------------- 训练判别器B --------------------------
        self.set_requires_grad(self.dis_B, True)
        d_opt_B.zero_grad()

        # 真实样本损失
        pred_real_B = self.dis_B(real_B)
        loss_dis_real_B = self.criterion_gan(pred_real_B, torch.ones_like(pred_real_B))

        # 假样本损失（用图像池）
        fake_B = self.fake_B_pool.push_and_pop(fake_B.detach())
        pred_fake_B = self.dis_B(fake_B)
        loss_dis_fake_B = self.criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B))

        # 总判别器B损失
        loss_dis_B = (loss_dis_real_B + loss_dis_fake_B) * 0.5
        self.manual_backward(loss_dis_B)
        d_opt_B.step()

        self.log('train/d_B_loss', loss_dis_B, prog_bar=True, sync_dist=True)

    def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['t1']
        real_B = batch['t2']

        # 生成样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 计算验证损失（用于checkpoint监控）
        loss_rec = (self.criterion_cycle(real_A, rec_A) + self.criterion_cycle(real_B, rec_B)) * 0.5
        self.log('val/rec_loss', loss_rec, prog_bar=True, sync_dist=True)  # 对应config中的monitor指标

        # 可视化（每10个epoch保存一次）
        if self.current_epoch % 10 == 0 and batch_idx == 0:
            vis = torch.cat([
                real_A[:4], fake_B[:4], rec_A[:4],
                real_B[:4], fake_A[:4], rec_B[:4]
            ], dim=0)
            vis = (vis + 1) / 2  # 反归一化
            grid = utils.make_grid(vis, nrow=4, padding=2)
            self.logger.experiment.add_image(
                f'val/samples_epoch_{self.current_epoch}',
                grid,
                self.current_epoch
            )

    def configure_optimizers(self):
        # 生成器优化器
        gen_params = itertools.chain(self.gen_A2B.parameters(), self.gen_B2A.parameters())
        g_opt = optim.Adam(gen_params, lr=self.hparams.g_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 判别器优化器
        d_opt_A = optim.Adam(self.dis_A.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))
        d_opt_B = optim.Adam(self.dis_B.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 学习率调度器（线性衰减）
        def lr_lambda(epoch):
            if epoch < self.hparams.epoch_decay:
                return 1.0
            return 1 - (epoch - self.hparams.epoch_decay) / (self.trainer.max_epochs - self.hparams.epoch_decay)

        # g_sched = optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=lr_lambda)
        # d_sched_A = optim.lr_scheduler.LambdaLR(d_opt_A, lr_lambda=lr_lambda)
        # d_sched_B = optim.lr_scheduler.LambdaLR(d_opt_B, lr_lambda=lr_lambda)

        g_sched = optim.lr_scheduler.LinearLR(g_opt, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)
        d_sched_A = optim.lr_scheduler.LinearLR(d_opt_A, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)
        d_sched_B = optim.lr_scheduler.LinearLR(d_opt_B, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)

        return [g_opt, d_opt_A, d_opt_B], [g_sched, d_sched_A, d_sched_B]
    
    # def img_saver(self, img, post_fix, i_type=".png", meta_data=None, random_num=None,**kwargs):
    #     """
    #     save img to self.root_path with post_fix

    #     Args:
    #         img (torch.Tensor): [description]
    #         post_fix (str): [description]
    #         type (str, optional): [description]. Defaults to "nii".
    #         meta_data ([type], optional): [description]. Defaults to None.
    #     """
    #     if hasattr(img, "meta"):
    #         meta_data = img.meta
    #     else:
    #         print("img dosen't has meta attribution use `None` as meta_dat")

    #     assert i_type in [".png", ".nii.gz", ".jpg"], "Only .nii or .jpg suffix file supported now"
    #     assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec","z_sample","xray1", "xray2", "rec"], "unsupported post_fix"

    #     img = img.squeeze(0)
    #     print(f"max value :{torch.max(img)}")
    #     print(f"min value :{torch.min(img)}")
        
    #     writer = "NibabelWriter" if "nii" in i_type else "PILWriter"
    #     out_ext = ".nii.gz" if "nii" in i_type else ".png"
        
    #     out_ext = f"{random_num}{out_ext}"
    #     # if post_fix == "ae_rec":
    #     #     MAX = torch.max(img)
    #     #     MIN = torch.min(img)
    #     #     img = 2*(img-MAX)/(MAX-MIN)-1
    #     # else:
    #     if post_fix == "label_x":
    #         #img = torch.clamp(img, min=0, max=1)
    #         print(f"max value :{torch.max(img)}")
    #         print(f"min value :{torch.min(img)}")
    #         saver = SaveImage(
    #             output_dir=self.root_path,
    #             output_ext=out_ext,
    #             output_postfix=post_fix,
    #             separate_folder=False,
    #             output_dtype=np.uint8,
    #             resample=False,
    #             squeeze_end_dims=True,
    #             writer=writer,
    #             **kwargs,
    #             )
    #         saver(img, meta_data=meta_data)
            
    #     elif post_fix == "label_rec":
    #         # 将图像数据中不为0的值变为1
            
    #         img = torch.clamp(img, min=-1, max=1) 
    #         img_cpu = img.cpu().numpy()
    #         #img = (img + 1) * 0.5
    #         # with open(os.path.join(self.root_path, "label_rec.txt"), "a") as f:
    #         #      f.write(str(img_cpu))
    #         #      f.write("\n")
    #         img = torch.where(img > 0.6, 1, 0)
    #         img = img.to(torch.uint8)
            
    #         #将img值打印到txt文件中
            

    #         print(f"max value :{torch.max(img)}")
    #         print(f"min value :{torch.min(img)}")
    #         #img = (img == 255) | (img == 254)
    #         print(f"max value :{torch.max(img)}")
    #         print(f"min value :{torch.min(img)}")
    #         saver = SaveImage(
    #             output_dir=self.root_path,
    #             output_ext=out_ext,
    #             output_postfix=post_fix,
    #             separate_folder=False,
    #             output_dtype=np.uint8,
    #             resample=False,
    #             squeeze_end_dims=True,
    #             writer=writer,
    #             **kwargs,
    #             )
    #         saver(img, meta_data=meta_data)
            
    #     else:
    #         img = torch.clamp(img, min=-1, max=1)
    #         img = (img + 1) * 127.5
    #         saver = SaveImage(
    #             output_dir=self.root_path,
    #             output_ext=out_ext,
    #             output_postfix=post_fix,
    #             separate_folder=False,
    #             output_dtype=np.uint8,
    #             resample=False,
    #             squeeze_end_dims=True,
    #             writer=writer,
    #             **kwargs,
    #         )
    #         saver(img, meta_data=meta_data)
    
    # def test_step(self, batch, batch_idx):
    #     """测试阶段：调用img_saver保存原始图与重建图"""
    #     # 1. 提取输入图像（原始图）和元数据（如果有）
    #     x = batch["image_T1"]  # 形状：[batch_size, C, H, W]（假设批量输入）
    #     batch_size = x.size(0)

    #     # 2. 模型推理（生成重建图）
    #     with torch.no_grad():  # 关闭梯度，加速推理
    #         recon_x = self(x)  # 重建图像，形状与x一致

    #     # 3. 为每个样本生成唯一随机数（确保原始图与重建图文件名关联）
    #     # 生成batch_size个1~9999的随机数（避免重名）
    #     random_nums = [random.sample(range(1, 10000), 1)[0] for _ in range(batch_size)]

    #     # 4. 遍历批次中的每个样本，调用img_saver保存
    #     for i in range(batch_size):
    #         # 当前样本的原始图和重建图
    #         x_i = x[i:i+1]  # 保留批次维度（[1, C, H, W]），避免img_saver squeeze后维度错误
    #         recon_x_i = recon_x[i:i+1]

    #         # 获取当前样本的元数据（如果有）
    #         meta_data_i = x_i.meta if hasattr(x_i, "meta") else None

    #         # 保存原始图：post_fix="origin_x"
    #         self.img_saver(img=x_i, post_fix="origin_x", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])

    #         # 保存重建图：post_fix="ae_rec"
    #         self.img_saver(img=recon_x_i, post_fix="ae_rec", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])
    def img_saver(self, img, post_fix, i_type=".png", base_name=None):
        """
        保存图像到 self.root_path，文件名为：{base_name}_{post_fix}.png

        参数：
        img: Tensor，形状可以是 [B,C,H,W] / [C,H,W] / [H,W]，值域假定在 [-1,1]
        post_fix: "origin_x" / "ae_rec" / "rec" / ...
        i_type: ".png" / ".jpg"
        base_name: 原始文件名去掉后缀，例如 "case001_T1"
        """
        assert i_type in [".png", ".jpg"], "这里只支持 2D png/jpg，可自行扩展"
        assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec", "cyclegan_rec", "T1_origin", "T2_fake", "T2_real",
                            "z_sample", "xray1", "xray2", "rec"], f"unsupported post_fix: {post_fix}"

        # ---- 统一到 [B,C,H,W] ----
        if img.dim() == 2:      # [H,W]
            img = img.unsqueeze(0).unsqueeze(0)  # -> [1,1,H,W]
        elif img.dim() == 3:    # [C,H,W]
            img = img.unsqueeze(0)              # -> [1,C,H,W]
        elif img.dim() == 4:    # [B,C,H,W]
            pass
        else:
            raise ValueError(f"Unexpected img shape {tuple(img.shape)} in img_saver")

        img = img.detach().cpu().float()
        B, C, H, W = img.shape
        os.makedirs(self.root_path, exist_ok=True)

        for b in range(B):
            img_b = img[b]  # [C,H,W]

            # ----- 数值归一化 -----
            # 统一 clamp 到 [-1,1] 后映射到 [0,255]
            img_b = torch.clamp(img_b, -1, 1)
            img_b = (img_b + 1.0) * 127.5
            img_b = img_b.clamp(0, 255).to(torch.uint8)

            # ----- 维度变换：Tensor -> numpy -----
            if C == 1:
                # 单通道：灰度图 [H,W]
                img_np = img_b[0].numpy()
            else:
                # 多通道：视为 RGB [C,H,W] -> [H,W,C]，再转 BGR 给 OpenCV
                img_np = einops.rearrange(img_b, "c h w -> h w c").numpy()
                if img_np.shape[2] == 3:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # ----- 构造文件名 -----
            if base_name is None:
                stem = f"{b:04d}"
            else:
                stem = str(base_name)

            filename = os.path.join(self.root_path, f"{stem}_{post_fix}{i_type}")
            cv2.imwrite(filename, img_np)
    
    def test_step(self, batch, batch_idx):
        x = batch["t1"]       # [B,C,H,W]
        y = batch["t2"]       # [B,C,H,W] 真实 T2
        names_T1 = batch["name_T1"] # list[str]
        names_T2 = batch["name_T2"] # list[str]

        B = x.size(0)

        with torch.no_grad():
            fake_y = self(x)   # T1 -> fake T2

        for i in range(B):
            base_name = os.path.splitext(names_T1[i])[0]

            x_i      = x[i:i+1]
            fake_y_i = fake_y[i:i+1]
            real_y_i = y[i:i+1]

            # 保存 T1 原图
            self.img_saver(x_i,      "T1_origin", i_type=".png", base_name=base_name)
            # 保存 fake T2
            self.img_saver(fake_y_i, "T2_fake",   i_type=".png", base_name=base_name)
            # 保存 real T2
            self.img_saver(real_y_i, "T2_real",   i_type=".png", base_name=base_name)


# -------------------------- CycleGAN主模型 --------------------------
class MaskCycleGAN(pl.LightningModule):
    def __init__(self, save_path, in_channels=1, base_channels=64, img_size=512,
                 g_lr=2e-4, d_lr=2e-4, beta1=0.5, beta2=0.999,
                 lambda_cycle=10.0, lambda_idt=5.0, lambda_mask=1.0, epoch_decay=100,
                 mask_min=0.0, mask_max=1.0, mask_th=50, mask_width=5,** kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.save_path = save_path  # 模型保存路径
        self.root_path = save_path
        os.makedirs(save_path, exist_ok=True)

        # 网络初始化
        self.gen_A2B = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.gen_B2A = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.dis_A = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )
        self.dis_B = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )

        # 辅助组件
        self.fake_A_pool = ImagePool()
        self.fake_B_pool = ImagePool()
        self.criterion_gan = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_idt = nn.L1Loss()
        self.criterion_mask = nn.L1Loss()  # 掩码损失函数

        # 禁用自动优化（多优化器需要手动控制）
        self.automatic_optimization = False
    
    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def forward(self, x, direction="A2B"):
        """推理接口：A→B或B→A"""
        if direction == "A2B":
            return self.gen_A2B(x)
        else:
            return self.gen_B2A(x)

    def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['image_T1']
        real_B = batch['image_T2']
        g_opt, d_opt_A, d_opt_B = self.optimizers()  # 手动获取优化器

        # -------------------------- 训练生成器 --------------------------
        self.set_requires_grad([self.dis_A, self.dis_B], False)  # 冻结判别器
        g_opt.zero_grad()
        # 生成假样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)
        # 循环一致性
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)
        # 身份映射（可选）
        idt_A = self.gen_B2A(real_A)
        idt_B = self.gen_A2B(real_B)
        # GAN损失
        pred_fake_B = self.dis_B(fake_B)
        pred_fake_A = self.dis_A(fake_A)
        loss_gan_A2B = self.criterion_gan(pred_fake_B, torch.ones_like(pred_fake_B))
        loss_gan_B2A = self.criterion_gan(pred_fake_A, torch.ones_like(pred_fake_A))
        loss_gan = (loss_gan_A2B + loss_gan_B2A) * 0.5
        # 循环损失
        loss_cycle_A = self.criterion_cycle(real_A, rec_A) * self.hparams.lambda_cycle
        loss_cycle_B = self.criterion_cycle(real_B, rec_B) * self.hparams.lambda_cycle
        loss_cycle = (loss_cycle_A + loss_cycle_B) * 0.5
        # 身份损失
        loss_idt_A = self.criterion_idt(real_A, idt_A) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt_B = self.criterion_idt(real_B, idt_B) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt = (loss_idt_A + loss_idt_B) * 0.5
        loss_mask = 0.0
        if self.hparams.lambda_mask > 0:
            # 提取原始图和生成图的粗掩码
            mask_real_A = MaskExtractor.extract_coarse_mask(
                real_A,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            mask_fake_B = MaskExtractor.extract_coarse_mask(
                fake_B,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            mask_real_B = MaskExtractor.extract_coarse_mask(
                real_B,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            mask_fake_A = MaskExtractor.extract_coarse_mask(
                fake_A,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            # 计算掩码L1损失
            loss_mask_A2B = self.criterion_mask(mask_fake_B, mask_real_A)
            loss_mask_B2A = self.criterion_mask(mask_fake_A, mask_real_B)
            loss_mask = self.hparams.lambda_mask * (loss_mask_A2B + loss_mask_B2A) * 0.5

        # 总生成器损失
        loss_gen = loss_gan + loss_cycle + loss_idt + loss_mask
        self.manual_backward(loss_gen)  # 手动反向传播
        g_opt.step()

        # 日志
        self.log('train/g_loss', loss_gen, prog_bar=True, sync_dist=True)
        self.log('train/g_gan', loss_gan, sync_dist=True)
        self.log('train/g_cycle', loss_cycle, sync_dist=True)
        self.log('train/g_mask', loss_mask, prog_bar=True, sync_dist=True)  # 掩码损失日志

        # -------------------------- 训练判别器A --------------------------
        self.set_requires_grad(self.dis_A, True)
        d_opt_A.zero_grad()

        # 真实样本损失
        pred_real_A = self.dis_A(real_A)
        loss_dis_real_A = self.criterion_gan(pred_real_A, torch.ones_like(pred_real_A))

        # 假样本损失（用图像池）
        fake_A = self.fake_A_pool.push_and_pop(fake_A.detach())
        pred_fake_A = self.dis_A(fake_A)
        loss_dis_fake_A = self.criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A))

        # 总判别器A损失
        loss_dis_A = (loss_dis_real_A + loss_dis_fake_A) * 0.5
        self.manual_backward(loss_dis_A)
        d_opt_A.step()

        self.log('train/d_A_loss', loss_dis_A, prog_bar=True, sync_dist=True)

        # -------------------------- 训练判别器B --------------------------
        self.set_requires_grad(self.dis_B, True)
        d_opt_B.zero_grad()

        # 真实样本损失
        pred_real_B = self.dis_B(real_B)
        loss_dis_real_B = self.criterion_gan(pred_real_B, torch.ones_like(pred_real_B))

        # 假样本损失（用图像池）
        fake_B = self.fake_B_pool.push_and_pop(fake_B.detach())
        pred_fake_B = self.dis_B(fake_B)
        loss_dis_fake_B = self.criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B))

        # 总判别器B损失
        loss_dis_B = (loss_dis_real_B + loss_dis_fake_B) * 0.5
        self.manual_backward(loss_dis_B)
        d_opt_B.step()

        self.log('train/d_B_loss', loss_dis_B, prog_bar=True, sync_dist=True)

    def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['image_T1']
        real_B = batch['image_T2']

        # 生成样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 计算验证损失（用于checkpoint监控）
        loss_rec = (self.criterion_cycle(real_A, rec_A) + self.criterion_cycle(real_B, rec_B)) * 0.5
        self.log('val/rec_loss', loss_rec, prog_bar=True, sync_dist=True)  # 对应config中的monitor指标

        # 可视化（每10个epoch保存一次）
        if self.current_epoch % 10 == 0 and batch_idx == 0:
            vis = torch.cat([
                real_A[:4], fake_B[:4], rec_A[:4],
                real_B[:4], fake_A[:4], rec_B[:4]
            ], dim=0)
            vis = (vis + 1) / 2  # 反归一化
            grid = utils.make_grid(vis, nrow=4, padding=2)
            self.logger.experiment.add_image(
                f'val/samples_epoch_{self.current_epoch}',
                grid,
                self.current_epoch
            )

    def configure_optimizers(self):
        # 生成器优化器
        gen_params = itertools.chain(self.gen_A2B.parameters(), self.gen_B2A.parameters())
        g_opt = optim.Adam(gen_params, lr=self.hparams.g_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 判别器优化器
        d_opt_A = optim.Adam(self.dis_A.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))
        d_opt_B = optim.Adam(self.dis_B.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 学习率调度器（线性衰减）
        def lr_lambda(epoch):
            if epoch < self.hparams.epoch_decay:
                return 1.0
            return 1 - (epoch - self.hparams.epoch_decay) / (self.trainer.max_epochs - self.hparams.epoch_decay)

        g_sched = optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=lr_lambda)
        d_sched_A = optim.lr_scheduler.LambdaLR(d_opt_A, lr_lambda=lr_lambda)
        d_sched_B = optim.lr_scheduler.LambdaLR(d_opt_B, lr_lambda=lr_lambda)

        return [g_opt, d_opt_A, d_opt_B], [g_sched, d_sched_A, d_sched_B]
    
    def img_saver(self, img, post_fix, i_type=".png", meta_data=None, random_num=None,**kwargs):
        """
        save img to self.root_path with post_fix

        Args:
            img (torch.Tensor): [description]
            post_fix (str): [description]
            type (str, optional): [description]. Defaults to "nii".
            meta_data ([type], optional): [description]. Defaults to None.
        """
        if hasattr(img, "meta"):
            meta_data = img.meta
        else:
            print("img dosen't has meta attribution use `None` as meta_dat")

        assert i_type in [".png", ".nii.gz", ".jpg"], "Only .nii or .jpg suffix file supported now"
        assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec","z_sample","xray1", "xray2", "rec"], "unsupported post_fix"

        img = img.squeeze(0)
        print(f"max value :{torch.max(img)}")
        print(f"min value :{torch.min(img)}")
        
        writer = "NibabelWriter" if "nii" in i_type else "PILWriter"
        out_ext = ".nii.gz" if "nii" in i_type else ".png"
        
        out_ext = f"{random_num}{out_ext}"
        if post_fix == "label_x":
            #img = torch.clamp(img, min=0, max=1)
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
                )
            saver(img, meta_data=meta_data)
            
        elif post_fix == "label_rec":
            # 将图像数据中不为0的值变为1
            
            img = torch.clamp(img, min=-1, max=1) 
            img_cpu = img.cpu().numpy()
            #img = (img + 1) * 0.5
            # with open(os.path.join(self.root_path, "label_rec.txt"), "a") as f:
            #      f.write(str(img_cpu))
            #      f.write("\n")
            img = torch.where(img > 0.6, 1, 0)
            img = img.to(torch.uint8)
            #将img值打印到txt文件中
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            #img = (img == 255) | (img == 254)
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
                )
            saver(img, meta_data=meta_data)
            
        else:
            img = torch.clamp(img, min=-1, max=1)
            img = (img + 1) * 127.5
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
            )
            saver(img, meta_data=meta_data)
    
    def test_step(self, batch, batch_idx):
        """测试阶段：调用img_saver保存原始图与重建图"""
        # 1. 提取输入图像（原始图）和元数据（如果有）
        x = batch["image_T1"]  # 形状：[batch_size, C, H, W]（假设批量输入）
        batch_size = x.size(0)

        # 2. 模型推理（生成重建图）
        with torch.no_grad():  # 关闭梯度，加速推理
            recon_x = self(x)  # 重建图像，形状与x一致

        # 3. 为每个样本生成唯一随机数（确保原始图与重建图文件名关联）
        # 生成batch_size个1~9999的随机数（避免重名）
        random_nums = [random.sample(range(1, 10000), 1)[0] for _ in range(batch_size)]

        # 4. 遍历批次中的每个样本，调用img_saver保存
        for i in range(batch_size):
            # 当前样本的原始图和重建图
            x_i = x[i:i+1]  # 保留批次维度（[1, C, H, W]），避免img_saver squeeze后维度错误
            recon_x_i = recon_x[i:i+1]

            # 获取当前样本的元数据（如果有）
            meta_data_i = x_i.meta if hasattr(x_i, "meta") else None

            # 保存原始图：post_fix="origin_x"
            self.img_saver(img=x_i, post_fix="origin_x", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])

            # 保存重建图：post_fix="ae_rec"
            self.img_saver(img=recon_x_i, post_fix="ae_rec", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])


class AttnCycleGAN(pl.LightningModule):
    def __init__(self, save_path, in_channels=1, base_channels=64, img_size=512,
                 g_lr=2e-4, d_lr=2e-4, beta1=0.5, beta2=0.999,
                 lambda_cycle=10.0, lambda_idt=5.0, epoch_decay=100, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.save_path = save_path  # 模型保存路径
        self.root_path = save_path
        os.makedirs(save_path, exist_ok=True)

        # 网络初始化
        self.gen_A2B = AttnGenerator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.gen_B2A = AttnGenerator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.dis_A = AttnDiscriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )
        self.dis_B = AttnDiscriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )

        # 辅助组件
        self.fake_A_pool = ImagePool()
        self.fake_B_pool = ImagePool()
        self.criterion_gan = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_idt = nn.L1Loss()
        # 禁用自动优化（多优化器需要手动控制）
        self.automatic_optimization = False
    
    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def forward(self, x, direction="A2B"):
        """推理接口：A→B或B→A"""
        if direction == "A2B":
            return self.gen_A2B(x)
        else:
            return self.gen_B2A(x)

    def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['image_T1']
        real_B = batch['image_T2']
        g_opt, d_opt_A, d_opt_B = self.optimizers()  # 手动获取优化器

        # -------------------------- 训练生成器 --------------------------
        self.set_requires_grad([self.dis_A, self.dis_B], False)  # 冻结判别器
        g_opt.zero_grad()

        # 生成假样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)

        # 循环一致性
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 身份映射（可选）
        idt_A = self.gen_B2A(real_A)
        idt_B = self.gen_A2B(real_B)

        # GAN损失
        pred_fake_B = self.dis_B(fake_B)
        pred_fake_A = self.dis_A(fake_A)
        loss_gan_A2B = self.criterion_gan(pred_fake_B, torch.ones_like(pred_fake_B))
        loss_gan_B2A = self.criterion_gan(pred_fake_A, torch.ones_like(pred_fake_A))
        loss_gan = (loss_gan_A2B + loss_gan_B2A) * 0.5

        # 循环损失
        loss_cycle_A = self.criterion_cycle(real_A, rec_A) * self.hparams.lambda_cycle
        loss_cycle_B = self.criterion_cycle(real_B, rec_B) * self.hparams.lambda_cycle
        loss_cycle = (loss_cycle_A + loss_cycle_B) * 0.5

        # 身份损失
        loss_idt_A = self.criterion_idt(real_A, idt_A) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt_B = self.criterion_idt(real_B, idt_B) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt = (loss_idt_A + loss_idt_B) * 0.5

        # 总生成器损失
        loss_gen = loss_gan + loss_cycle + loss_idt
        self.manual_backward(loss_gen)  # 手动反向传播
        g_opt.step()

        # 日志
        self.log('train/g_loss', loss_gen, prog_bar=True, sync_dist=True)
        self.log('train/g_gan', loss_gan, sync_dist=True)
        self.log('train/g_cycle', loss_cycle, sync_dist=True)

        # -------------------------- 训练判别器A --------------------------
        self.set_requires_grad(self.dis_A, True)
        d_opt_A.zero_grad()

        # 真实样本损失
        pred_real_A = self.dis_A(real_A)
        loss_dis_real_A = self.criterion_gan(pred_real_A, torch.ones_like(pred_real_A))

        # 假样本损失（用图像池）
        fake_A = self.fake_A_pool.push_and_pop(fake_A.detach())
        pred_fake_A = self.dis_A(fake_A)
        loss_dis_fake_A = self.criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A))

        # 总判别器A损失
        loss_dis_A = (loss_dis_real_A + loss_dis_fake_A) * 0.5
        self.manual_backward(loss_dis_A)
        d_opt_A.step()

        self.log('train/d_A_loss', loss_dis_A, prog_bar=True, sync_dist=True)

        # -------------------------- 训练判别器B --------------------------
        self.set_requires_grad(self.dis_B, True)
        d_opt_B.zero_grad()

        # 真实样本损失
        pred_real_B = self.dis_B(real_B)
        loss_dis_real_B = self.criterion_gan(pred_real_B, torch.ones_like(pred_real_B))

        # 假样本损失（用图像池）
        fake_B = self.fake_B_pool.push_and_pop(fake_B.detach())
        pred_fake_B = self.dis_B(fake_B)
        loss_dis_fake_B = self.criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B))

        # 总判别器B损失
        loss_dis_B = (loss_dis_real_B + loss_dis_fake_B) * 0.5
        self.manual_backward(loss_dis_B)
        d_opt_B.step()

        self.log('train/d_B_loss', loss_dis_B, prog_bar=True, sync_dist=True)

    def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['image_T1']
        real_B = batch['image_T2']

        # 生成样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 计算验证损失（用于checkpoint监控）
        loss_rec = (self.criterion_cycle(real_A, rec_A) + self.criterion_cycle(real_B, rec_B)) * 0.5
        self.log('val/rec_loss', loss_rec, prog_bar=True, sync_dist=True)  # 对应config中的monitor指标

        # 可视化（每10个epoch保存一次）
        if self.current_epoch % 10 == 0 and batch_idx == 0:
            vis = torch.cat([
                real_A[:4], fake_B[:4], rec_A[:4],
                real_B[:4], fake_A[:4], rec_B[:4]
            ], dim=0)
            vis = (vis + 1) / 2  # 反归一化
            grid = utils.make_grid(vis, nrow=4, padding=2)
            self.logger.experiment.add_image(
                f'val/samples_epoch_{self.current_epoch}',
                grid,
                self.current_epoch
            )

    def configure_optimizers(self):
        # 生成器优化器
        gen_params = itertools.chain(self.gen_A2B.parameters(), self.gen_B2A.parameters())
        g_opt = optim.Adam(gen_params, lr=self.hparams.g_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 判别器优化器
        d_opt_A = optim.Adam(self.dis_A.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))
        d_opt_B = optim.Adam(self.dis_B.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 学习率调度器（线性衰减）
        def lr_lambda(epoch):
            if epoch < self.hparams.epoch_decay:
                return 1.0
            return 1 - (epoch - self.hparams.epoch_decay) / (self.trainer.max_epochs - self.hparams.epoch_decay)

        g_sched = optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=lr_lambda)
        d_sched_A = optim.lr_scheduler.LambdaLR(d_opt_A, lr_lambda=lr_lambda)
        d_sched_B = optim.lr_scheduler.LambdaLR(d_opt_B, lr_lambda=lr_lambda)

        return [g_opt, d_opt_A, d_opt_B], [g_sched, d_sched_A, d_sched_B]
    
    def img_saver(self, img, post_fix, i_type=".png", meta_data=None, random_num=None,**kwargs):
        """
        save img to self.root_path with post_fix

        Args:
            img (torch.Tensor): [description]
            post_fix (str): [description]
            type (str, optional): [description]. Defaults to "nii".
            meta_data ([type], optional): [description]. Defaults to None.
        """
        if hasattr(img, "meta"):
            meta_data = img.meta
        else:
            print("img dosen't has meta attribution use `None` as meta_dat")

        assert i_type in [".png", ".nii.gz", ".jpg"], "Only .nii or .jpg suffix file supported now"
        assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec","z_sample","xray1", "xray2", "rec"], "unsupported post_fix"

        img = img.squeeze(0)
        print(f"max value :{torch.max(img)}")
        print(f"min value :{torch.min(img)}")
        
        writer = "NibabelWriter" if "nii" in i_type else "PILWriter"
        out_ext = ".nii.gz" if "nii" in i_type else ".png"
        
        out_ext = f"{random_num}{out_ext}"
        # if post_fix == "ae_rec":
        #     MAX = torch.max(img)
        #     MIN = torch.min(img)
        #     img = 2*(img-MAX)/(MAX-MIN)-1
        # else:
        if post_fix == "label_x":
            #img = torch.clamp(img, min=0, max=1)
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
                )
            saver(img, meta_data=meta_data)
            
        elif post_fix == "label_rec":
            # 将图像数据中不为0的值变为1
            
            img = torch.clamp(img, min=-1, max=1) 
            img_cpu = img.cpu().numpy()
            #img = (img + 1) * 0.5
            # with open(os.path.join(self.root_path, "label_rec.txt"), "a") as f:
            #      f.write(str(img_cpu))
            #      f.write("\n")
            img = torch.where(img > 0.6, 1, 0)
            img = img.to(torch.uint8)
            
            #将img值打印到txt文件中
            

            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            #img = (img == 255) | (img == 254)
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
                )
            saver(img, meta_data=meta_data)
            
        else:
            img = torch.clamp(img, min=-1, max=1)
            img = (img + 1) * 127.5
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
            )
            saver(img, meta_data=meta_data)
    
    def test_step(self, batch, batch_idx):
        """测试阶段：调用img_saver保存原始图与重建图"""
        # 1. 提取输入图像（原始图）和元数据（如果有）
        x = batch["image_T1"]  # 形状：[batch_size, C, H, W]（假设批量输入）
        batch_size = x.size(0)

        # 2. 模型推理（生成重建图）
        with torch.no_grad():  # 关闭梯度，加速推理
            recon_x = self(x)  # 重建图像，形状与x一致

        # 3. 为每个样本生成唯一随机数（确保原始图与重建图文件名关联）
        # 生成batch_size个1~9999的随机数（避免重名）
        random_nums = [random.sample(range(1, 10000), 1)[0] for _ in range(batch_size)]

        # 4. 遍历批次中的每个样本，调用img_saver保存
        for i in range(batch_size):
            # 当前样本的原始图和重建图
            x_i = x[i:i+1]  # 保留批次维度（[1, C, H, W]），避免img_saver squeeze后维度错误
            recon_x_i = recon_x[i:i+1]

            # 获取当前样本的元数据（如果有）
            meta_data_i = x_i.meta if hasattr(x_i, "meta") else None

            # 保存原始图：post_fix="origin_x"
            self.img_saver(img=x_i, post_fix="origin_x", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])

            # 保存重建图：post_fix="ae_rec"
            self.img_saver(img=recon_x_i, post_fix="ae_rec", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])


import torch.nn.functional as F

def mind_feature(image, neigh_size=5, eps=1e-5):
    """
    计算输入图像的 MIND (Modality Independent Neighbourhood Descriptor) 特征。
    
    Args:
        image (torch.Tensor): 输入图像张量，形状为 (B, C, H, W)。
        neigh_size (int): 邻域大小，必须是奇数，例如 3, 5, 7 等。
        eps (float): 用于数值稳定性，避免除以零。
    
    Returns:
        torch.Tensor: MIND 特征图，形状为 (B, (neigh_size^2 - 1), H', W')。
                     其中 H' = H - neigh_size + 1, W' = W - neigh_size + 1。
    """
    B, C, H, W = image.shape

    # 1. 计算局部方差 Vimg
    # 使用卷积来高效计算每个像素周围的局部均值
    kernel = torch.ones(1, 1, 3, 3, device=image.device) / 4.0
    # 为了处理多通道，我们将 kernel 扩展到 C 个输入通道
    kernel = kernel.repeat(C, 1, 1, 1)
    
    # 计算局部均值
    local_mean = F.conv2d(image, kernel, padding=1, groups=C)
    # 计算局部方差的近似 (这里用均值的差来近似)
    # 原始 MIND 论文中 Vimg 是通过与上下左右四个邻居的差来计算的
    # 为了简化，我们这里直接使用局部均值的差作为方差的估计
    # 这是一个常见的简化实现，效果类似
    Vimg = torch.abs(image - local_mean) + eps

    # 2. 生成所有邻域偏移
    assert neigh_size % 2 == 1, "neigh_size 必须是奇数"
    offset = neigh_size // 2
    shifts = [(dx, dy) for dx in range(-offset, offset + 1) for dy in range(-offset, offset + 1)]
    shifts.remove((0, 0)) # 移除中心像素本身

    # 3. 计算 MIND 特征
    mind_features = []
    for dx, dy in shifts:
        # 对图像进行偏移
        shifted_image = torch.roll(image, shifts=(dx, dy), dims=(2, 3))
        
        # 计算与中心像素的差异，并除以局部方差进行归一化
        diff = torch.abs(image - shifted_image)
        normalized_diff = diff / Vimg
        
        # 应用指数函数
        mind_feature = torch.exp(-normalized_diff)
        
        # 由于我们进行了 roll，图像边缘的像素实际上是从另一边卷过来的，这是不对的
        # 因此，我们需要裁剪掉边缘部分，以得到正确的特征图大小
        mind_feature = mind_feature[:, :, offset:-offset, offset:-offset]
        
        mind_features.append(mind_feature)

    # 4. 将所有方向的特征拼接起来
    # 结果形状为 (B, C * (neigh_size^2 - 1), H', W')
    # 如果输入是单通道 (C=1)，则形状为 (B, (neigh_size^2 - 1), H', W')
    output = torch.cat(mind_features, dim=1)
    
    return output

class MINMCycleGAN(pl.LightningModule):
    def __init__(self, save_path, in_channels=1, base_channels=64, img_size=512,
                 g_lr=2e-4, d_lr=2e-4, beta1=0.5, beta2=0.999,
                 lambda_cycle=100.0, lambda_idt=5.0, epoch_decay=100, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.save_path = save_path  # 模型保存路径
        self.root_path = save_path
        os.makedirs(save_path, exist_ok=True)

        # 网络初始化
        self.gen_A2B = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.gen_B2A = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.dis_A = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )
        self.dis_B = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )

        # 辅助组件
        self.fake_A_pool = ImagePool()
        self.fake_B_pool = ImagePool()
        self.criterion_gan = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_idt = nn.L1Loss()
        self.criterion_mask = nn.L1Loss()  # 掩码损失函数

        # 禁用自动优化（多优化器需要手动控制）
        self.automatic_optimization = False
    
    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def forward(self, x, direction="A2B"):
        """推理接口：A→B或B→A"""
        if direction == "A2B":
            return self.gen_A2B(x)
        else:
            return self.gen_B2A(x)

    def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['image_T1']
        real_B = batch['image_T2']
        g_opt, d_opt_A, d_opt_B = self.optimizers()  # 手动获取优化器

        # -------------------------- 训练生成器 --------------------------
        self.set_requires_grad([self.dis_A, self.dis_B], False)  # 冻结判别器
        g_opt.zero_grad()

        # 生成假样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)

        # 循环一致性
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 2. 计算 real 和 fake 图像的 MIND 特征
        # 注意：MIND 特征计算会使图像尺寸变小，所以我们需要使用较小的邻域或确保后续损失计算时尺寸匹配
        # 为了简化，我们可以只对 real_A 和 fake_B，real_B 和 fake_A 计算 MIND 损失
        real_A_mind = mind_feature(real_A, neigh_size=3)
        fake_B_mind = mind_feature(fake_B, neigh_size=3)

        real_B_mind = mind_feature(real_B, neigh_size=3)
        fake_A_mind = mind_feature(fake_A, neigh_size=3)

        # 身份映射（可选）
        idt_A = self.gen_B2A(real_A)
        idt_B = self.gen_A2B(real_B)

        # GAN损失
        pred_fake_B = self.dis_B(fake_B)
        pred_fake_A = self.dis_A(fake_A)
        loss_gan_A2B = self.criterion_gan(pred_fake_B, torch.ones_like(pred_fake_B))
        loss_gan_B2A = self.criterion_gan(pred_fake_A, torch.ones_like(pred_fake_A))
        loss_gan = (loss_gan_A2B + loss_gan_B2A) * 0.5

        # 循环损失
        loss_cycle_A = self.criterion_cycle(real_A, rec_A) * self.hparams.lambda_cycle
        loss_cycle_B = self.criterion_cycle(real_B, rec_B) * self.hparams.lambda_cycle
        loss_cycle = (loss_cycle_A + loss_cycle_B) * 0.5

        # 3. 计算 MIND 损失
        # 使用 L1 损失来比较特征图的差异
        lambda_mind = 1.0  # MIND 损失的权重，你需要根据实验效果调整
        loss_mind_A = self.criterion_cycle(real_A_mind, fake_B_mind)
        loss_mind_B = self.criterion_cycle(real_B_mind, fake_A_mind)
        total_mind_loss = lambda_mind * (loss_mind_A + loss_mind_B)

        # 身份损失
        loss_idt_A = self.criterion_idt(real_A, idt_A) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt_B = self.criterion_idt(real_B, idt_B) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt = (loss_idt_A + loss_idt_B) * 0.5

        # 总生成器损失
        loss_gen = loss_gan + loss_cycle + loss_idt + total_mind_loss
        self.manual_backward(loss_gen)  # 手动反向传播
        g_opt.step()

        # 日志
        self.log('train/g_loss', loss_gen, prog_bar=True, sync_dist=True)
        self.log('train/g_gan', loss_gan, sync_dist=True)
        self.log('train/g_cycle', loss_cycle, sync_dist=True)
        self.log('train/mind', total_mind_loss, sync_dist=True)

        # -------------------------- 训练判别器A --------------------------
        self.set_requires_grad(self.dis_A, True)
        d_opt_A.zero_grad()

        # 真实样本损失
        pred_real_A = self.dis_A(real_A)
        loss_dis_real_A = self.criterion_gan(pred_real_A, torch.ones_like(pred_real_A))

        # 假样本损失（用图像池）
        fake_A = self.fake_A_pool.push_and_pop(fake_A.detach())
        pred_fake_A = self.dis_A(fake_A)
        loss_dis_fake_A = self.criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A))

        # 总判别器A损失
        loss_dis_A = (loss_dis_real_A + loss_dis_fake_A) * 0.5
        self.manual_backward(loss_dis_A)
        d_opt_A.step()

        self.log('train/d_A_loss', loss_dis_A, prog_bar=True, sync_dist=True)

        # -------------------------- 训练判别器B --------------------------
        self.set_requires_grad(self.dis_B, True)
        d_opt_B.zero_grad()

        # 真实样本损失
        pred_real_B = self.dis_B(real_B)
        loss_dis_real_B = self.criterion_gan(pred_real_B, torch.ones_like(pred_real_B))

        # 假样本损失（用图像池）
        fake_B = self.fake_B_pool.push_and_pop(fake_B.detach())
        pred_fake_B = self.dis_B(fake_B)
        loss_dis_fake_B = self.criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B))

        # 总判别器B损失
        loss_dis_B = (loss_dis_real_B + loss_dis_fake_B) * 0.5
        self.manual_backward(loss_dis_B)
        d_opt_B.step()

        self.log('train/d_B_loss', loss_dis_B, prog_bar=True, sync_dist=True)

    def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['image_T1']
        real_B = batch['image_T2']

        # 生成样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 计算验证损失（用于checkpoint监控）
        loss_rec = (self.criterion_cycle(real_A, rec_A) + self.criterion_cycle(real_B, rec_B)) * 0.5
        self.log('val/rec_loss', loss_rec, prog_bar=True, sync_dist=True)  # 对应config中的monitor指标

        # 可视化（每10个epoch保存一次）
        if self.current_epoch % 10 == 0 and batch_idx == 0:
            vis = torch.cat([
                real_A[:4], fake_B[:4], rec_A[:4],
                real_B[:4], fake_A[:4], rec_B[:4]
            ], dim=0)
            vis = (vis + 1) / 2  # 反归一化
            grid = utils.make_grid(vis, nrow=4, padding=2)
            self.logger.experiment.add_image(
                f'val/samples_epoch_{self.current_epoch}',
                grid,
                self.current_epoch
            )

    def configure_optimizers(self):
        # 生成器优化器
        gen_params = itertools.chain(self.gen_A2B.parameters(), self.gen_B2A.parameters())
        g_opt = optim.Adam(gen_params, lr=self.hparams.g_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 判别器优化器
        d_opt_A = optim.Adam(self.dis_A.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))
        d_opt_B = optim.Adam(self.dis_B.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 学习率调度器（线性衰减）
        def lr_lambda(epoch):
            if epoch < self.hparams.epoch_decay:
                return 1.0
            return 1 - (epoch - self.hparams.epoch_decay) / (self.trainer.max_epochs - self.hparams.epoch_decay)

        g_sched = optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=lr_lambda)
        d_sched_A = optim.lr_scheduler.LambdaLR(d_opt_A, lr_lambda=lr_lambda)
        d_sched_B = optim.lr_scheduler.LambdaLR(d_opt_B, lr_lambda=lr_lambda)

        # g_sched = optim.lr_scheduler.LinearLR(g_opt, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)
        # d_sched_A = optim.lr_scheduler.LinearLR(d_opt_A, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)
        # d_sched_B = optim.lr_scheduler.LinearLR(d_opt_B, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)

        return [g_opt, d_opt_A, d_opt_B], [g_sched, d_sched_A, d_sched_B]
    
    def img_saver(self, img, post_fix, i_type=".png", meta_data=None, random_num=None,**kwargs):
        """
        save img to self.root_path with post_fix

        Args:
            img (torch.Tensor): [description]
            post_fix (str): [description]
            type (str, optional): [description]. Defaults to "nii".
            meta_data ([type], optional): [description]. Defaults to None.
        """
        if hasattr(img, "meta"):
            meta_data = img.meta
        else:
            print("img dosen't has meta attribution use `None` as meta_dat")

        assert i_type in [".png", ".nii.gz", ".jpg"], "Only .nii or .jpg suffix file supported now"
        assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec","z_sample","xray1", "xray2", "rec"], "unsupported post_fix"

        img = img.squeeze(0)
        print(f"max value :{torch.max(img)}")
        print(f"min value :{torch.min(img)}")
        
        writer = "NibabelWriter" if "nii" in i_type else "PILWriter"
        out_ext = ".nii.gz" if "nii" in i_type else ".png"
        
        out_ext = f"{random_num}{out_ext}"
        # if post_fix == "ae_rec":
        #     MAX = torch.max(img)
        #     MIN = torch.min(img)
        #     img = 2*(img-MAX)/(MAX-MIN)-1
        # else:
        if post_fix == "label_x":
            #img = torch.clamp(img, min=0, max=1)
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
                )
            saver(img, meta_data=meta_data)
            
        elif post_fix == "label_rec":
            # 将图像数据中不为0的值变为1
            
            img = torch.clamp(img, min=-1, max=1) 
            img_cpu = img.cpu().numpy()
            #img = (img + 1) * 0.5
            # with open(os.path.join(self.root_path, "label_rec.txt"), "a") as f:
            #      f.write(str(img_cpu))
            #      f.write("\n")
            img = torch.where(img > 0.6, 1, 0)
            img = img.to(torch.uint8)
            
            #将img值打印到txt文件中
            

            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            #img = (img == 255) | (img == 254)
            print(f"max value :{torch.max(img)}")
            print(f"min value :{torch.min(img)}")
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
                )
            saver(img, meta_data=meta_data)
            
        else:
            img = torch.clamp(img, min=-1, max=1)
            img = (img + 1) * 127.5
            saver = SaveImage(
                output_dir=self.root_path,
                output_ext=out_ext,
                output_postfix=post_fix,
                separate_folder=False,
                output_dtype=np.uint8,
                resample=False,
                squeeze_end_dims=True,
                writer=writer,
                **kwargs,
            )
            saver(img, meta_data=meta_data)
    
    def test_step(self, batch, batch_idx):
        """测试阶段：调用img_saver保存原始图与重建图"""
        # 1. 提取输入图像（原始图）和元数据（如果有）
        x = batch["t2"]  # 形状：[batch_size, C, H, W]（假设批量输入）
        batch_size = x.size(0)

        # 2. 模型推理（生成重建图）
        with torch.no_grad():  # 关闭梯度，加速推理
            recon_x = self(x)  # 重建图像，形状与x一致

        # 3. 为每个样本生成唯一随机数（确保原始图与重建图文件名关联）
        # 生成batch_size个1~9999的随机数（避免重名）
        random_nums = [random.sample(range(1, 10000), 1)[0] for _ in range(batch_size)]

        # 4. 遍历批次中的每个样本，调用img_saver保存
        for i in range(batch_size):
            # 当前样本的原始图和重建图
            x_i = x[i:i+1]  # 保留批次维度（[1, C, H, W]），避免img_saver squeeze后维度错误
            recon_x_i = recon_x[i:i+1]

            # 获取当前样本的元数据（如果有）
            meta_data_i = x_i.meta if hasattr(x_i, "meta") else None

            # 保存原始图：post_fix="origin_x"
            self.img_saver(img=x_i, post_fix="origin_x", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])

            # 保存重建图：post_fix="ae_rec"
            self.img_saver(img=recon_x_i, post_fix="ae_rec", i_type=".png", meta_data=meta_data_i, random_num=random_nums[i])

class MINMMaskCycleGAN(pl.LightningModule):
    def __init__(self, save_path, in_channels=1, base_channels=64, img_size=512,
                 g_lr=2e-4, d_lr=2e-4, beta1=0.5, beta2=0.999,
                 lambda_cycle=10.0, lambda_idt=5.0, lambda_mask=0.01, epoch_decay=100,
                 mask_min=0.0, mask_max=1.0, mask_th=50, mask_width=5,** kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.save_path = save_path  # 模型保存路径
        self.root_path = save_path
        os.makedirs(save_path, exist_ok=True)

        # 网络初始化
        self.gen_A2B = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.gen_B2A = Generator(
            in_channels=in_channels,
            base_channels=base_channels,
            img_size=img_size,
            apply_dp=False
        )
        self.dis_A = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )
        self.dis_B = Discriminator(
            in_channels=in_channels,
            base_channels=base_channels
        )

        # 辅助组件
        self.fake_A_pool = ImagePool()
        self.fake_B_pool = ImagePool()
        self.criterion_gan = nn.MSELoss()
        self.criterion_cycle = nn.L1Loss()
        self.criterion_idt = nn.L1Loss()
        self.criterion_mask = nn.L1Loss()  # 掩码损失函数

        # 禁用自动优化（多优化器需要手动控制）
        self.automatic_optimization = False
    
    def init_from_ckpt(self, path, ignore_keys=list()):
        sd = torch.load(path, map_location="cpu")["state_dict"]
        keys = list(sd.keys())
        for k in keys:
            for ik in ignore_keys:
                if k.startswith(ik):
                    print("Deleting key {} from state_dict.".format(k))
                    del sd[k]
        self.load_state_dict(sd, strict=False)
        print(f"Restored from {path}")

    @staticmethod
    def set_requires_grad(nets, requires_grad=False):
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            if net is not None:
                for param in net.parameters():
                    param.requires_grad = requires_grad

    def forward(self, x, direction="A2B"):
        """推理接口：A→B或B→A"""
        if direction == "A2B":
            return self.gen_A2B(x)
        else:
            return self.gen_B2A(x)

    def training_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['flair']
        real_B = batch['t2']
        g_opt, d_opt_A, d_opt_B = self.optimizers()  # 手动获取优化器

        # -------------------------- 训练生成器 --------------------------
        self.set_requires_grad([self.dis_A, self.dis_B], False)  # 冻结判别器
        g_opt.zero_grad()

        # 生成假样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)

        # 循环一致性
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 2. 计算 real 和 fake 图像的 MIND 特征
        # 注意：MIND 特征计算会使图像尺寸变小，所以我们需要使用较小的邻域或确保后续损失计算时尺寸匹配
        # 为了简化，我们可以只对 real_A 和 fake_B，real_B 和 fake_A 计算 MIND 损失
        real_A_mind = mind_feature(real_A, neigh_size=3)
        fake_B_mind = mind_feature(fake_B, neigh_size=3)

        real_B_mind = mind_feature(real_B, neigh_size=3)
        fake_A_mind = mind_feature(fake_A, neigh_size=3)

        # 身份映射（可选）
        idt_A = self.gen_B2A(real_A)
        idt_B = self.gen_A2B(real_B)

        # GAN损失
        pred_fake_B = self.dis_B(fake_B)
        pred_fake_A = self.dis_A(fake_A)
        loss_gan_A2B = self.criterion_gan(pred_fake_B, torch.ones_like(pred_fake_B))
        loss_gan_B2A = self.criterion_gan(pred_fake_A, torch.ones_like(pred_fake_A))
        loss_gan = (loss_gan_A2B + loss_gan_B2A) * 0.5

        # 循环损失
        loss_cycle_A = self.criterion_cycle(real_A, rec_A) * self.hparams.lambda_cycle
        loss_cycle_B = self.criterion_cycle(real_B, rec_B) * self.hparams.lambda_cycle
        loss_cycle = (loss_cycle_A + loss_cycle_B) * 0.5

        # 3. 计算 MIND 损失
        # 使用 L1 损失来比较特征图的差异
        lambda_mind = 0.5  # MIND 损失的权重，你需要根据实验效果调整
        loss_mind_A = self.criterion_cycle(real_A_mind, fake_B_mind)
        loss_mind_B = self.criterion_cycle(real_B_mind, fake_A_mind)
        total_mind_loss = lambda_mind * (loss_mind_A + loss_mind_B)

        # 身份损失
        loss_idt_A = self.criterion_idt(real_A, idt_A) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt_B = self.criterion_idt(real_B, idt_B) * self.hparams.lambda_cycle * self.hparams.lambda_idt
        loss_idt = (loss_idt_A + loss_idt_B) * 0.5

        loss_mask = 0.0
        if self.hparams.lambda_mask > 0:
            # 提取原始图和生成图的粗掩码
            mask_real_A = MaskExtractor.extract_coarse_mask(
                real_A,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            mask_fake_B = MaskExtractor.extract_coarse_mask(
                fake_B,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            mask_real_B = MaskExtractor.extract_coarse_mask(
                real_B,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            mask_fake_A = MaskExtractor.extract_coarse_mask(
                fake_A,
                mask_min=self.hparams.mask_min,
                mask_max=self.hparams.mask_max,
                mask_th=self.hparams.mask_th,
                mask_width=self.hparams.mask_width
            )
            # 计算掩码L1损失
            loss_mask_A2B = self.criterion_mask(mask_fake_B, mask_real_A)
            loss_mask_B2A = self.criterion_mask(mask_fake_A, mask_real_B)
            loss_mask = self.hparams.lambda_mask * (loss_mask_A2B + loss_mask_B2A) * 0.5

        # 总生成器损失
        loss_gen = loss_gan + loss_cycle + loss_idt + total_mind_loss + loss_mask
        self.manual_backward(loss_gen)  # 手动反向传播
        g_opt.step()

        # 日志
        self.log('train/g_loss', loss_gen, prog_bar=True, sync_dist=True)
        self.log('train/g_gan', loss_gan, sync_dist=True)
        self.log('train/g_cycle', loss_cycle, sync_dist=True)
        self.log('train/mind', total_mind_loss, prog_bar=True, sync_dist=True)
        self.log('train/g_mask', loss_mask, prog_bar=True, sync_dist=True)  # 掩码损失日志

        # -------------------------- 训练判别器A --------------------------
        self.set_requires_grad(self.dis_A, True)
        d_opt_A.zero_grad()

        # 真实样本损失
        pred_real_A = self.dis_A(real_A)
        loss_dis_real_A = self.criterion_gan(pred_real_A, torch.ones_like(pred_real_A))

        # 假样本损失（用图像池）
        fake_A = self.fake_A_pool.push_and_pop(fake_A.detach())
        pred_fake_A = self.dis_A(fake_A)
        loss_dis_fake_A = self.criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A))

        # 总判别器A损失
        loss_dis_A = (loss_dis_real_A + loss_dis_fake_A) * 0.5
        self.manual_backward(loss_dis_A)
        d_opt_A.step()

        self.log('train/d_A_loss', loss_dis_A, prog_bar=True, sync_dist=True)

        # -------------------------- 训练判别器B --------------------------
        self.set_requires_grad(self.dis_B, True)
        d_opt_B.zero_grad()

        # 真实样本损失
        pred_real_B = self.dis_B(real_B)
        loss_dis_real_B = self.criterion_gan(pred_real_B, torch.ones_like(pred_real_B))

        # 假样本损失（用图像池）
        fake_B = self.fake_B_pool.push_and_pop(fake_B.detach())
        pred_fake_B = self.dis_B(fake_B)
        loss_dis_fake_B = self.criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B))

        # 总判别器B损失
        loss_dis_B = (loss_dis_real_B + loss_dis_fake_B) * 0.5
        self.manual_backward(loss_dis_B)
        d_opt_B.step()

        self.log('train/d_B_loss', loss_dis_B, prog_bar=True, sync_dist=True)

    def validation_step(self, batch, batch_idx) -> STEP_OUTPUT:
        real_A = batch['t1']
        real_B = batch['t2']

        # 生成样本
        fake_B = self.gen_A2B(real_A)
        fake_A = self.gen_B2A(real_B)
        rec_A = self.gen_B2A(fake_B)
        rec_B = self.gen_A2B(fake_A)

        # 计算验证损失（用于checkpoint监控）
        loss_rec = (self.criterion_cycle(real_A, rec_A) + self.criterion_cycle(real_B, rec_B)) * 0.5
        self.log('val/rec_loss', loss_rec, prog_bar=True, sync_dist=True)  # 对应config中的monitor指标

        # 可视化（每10个epoch保存一次）
        if self.current_epoch % 10 == 0 and batch_idx == 0:
            vis = torch.cat([
                real_A[:4], fake_B[:4], rec_A[:4],
                real_B[:4], fake_A[:4], rec_B[:4]
            ], dim=0)
            vis = (vis + 1) / 2  # 反归一化
            grid = utils.make_grid(vis, nrow=4, padding=2)
            self.logger.experiment.add_image(
                f'val/samples_epoch_{self.current_epoch}',
                grid,
                self.current_epoch
            )

    def configure_optimizers(self):
        # 生成器优化器
        gen_params = itertools.chain(self.gen_A2B.parameters(), self.gen_B2A.parameters())
        g_opt = optim.Adam(gen_params, lr=self.hparams.g_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 判别器优化器
        d_opt_A = optim.Adam(self.dis_A.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))
        d_opt_B = optim.Adam(self.dis_B.parameters(), lr=self.hparams.d_lr, betas=(self.hparams.beta1, self.hparams.beta2))

        # 学习率调度器（线性衰减）
        def lr_lambda(epoch):
            if epoch < self.hparams.epoch_decay:
                return 1.0
            return 1 - (epoch - self.hparams.epoch_decay) / (self.trainer.max_epochs - self.hparams.epoch_decay)

        g_sched = optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=lr_lambda)
        d_sched_A = optim.lr_scheduler.LambdaLR(d_opt_A, lr_lambda=lr_lambda)
        d_sched_B = optim.lr_scheduler.LambdaLR(d_opt_B, lr_lambda=lr_lambda)

        # g_sched = optim.lr_scheduler.LinearLR(g_opt, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)
        # d_sched_A = optim.lr_scheduler.LinearLR(d_opt_A, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)
        # d_sched_B = optim.lr_scheduler.LinearLR(d_opt_B, start_factor=1.0, end_factor=0.0, total_iters=self.hparams.epoch_decay)

        return [g_opt, d_opt_A, d_opt_B], [g_sched, d_sched_A, d_sched_B]
    
    def img_saver(self, img, post_fix, i_type=".png", base_name=None):
        """
        保存图像到 self.root_path，文件名为：{base_name}_{post_fix}.png

        参数：
        img: Tensor，形状可以是 [B,C,H,W] / [C,H,W] / [H,W]，值域假定在 [-1,1]
        post_fix: "origin_x" / "ae_rec" / "rec" / ...
        i_type: ".png" / ".jpg"
        base_name: 原始文件名去掉后缀，例如 "case001_T1"
        """
        assert i_type in [".png", ".jpg"], "这里只支持 2D png/jpg，可自行扩展"
        assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec", "cyclegan_rec", "PD_origin", "T2_fake", "T2_real", "CT_origin", "MR_fake", "MR_real", "T2_origin", "T1_fake", "T1_real",
                            "z_sample", "xray1", "xray2", "rec"], f"unsupported post_fix: {post_fix}"

        # ---- 统一到 [B,C,H,W] ----
        if img.dim() == 2:      # [H,W]
            img = img.unsqueeze(0).unsqueeze(0)  # -> [1,1,H,W]
        elif img.dim() == 3:    # [C,H,W]
            img = img.unsqueeze(0)              # -> [1,C,H,W]
        elif img.dim() == 4:    # [B,C,H,W]
            pass
        else:
            raise ValueError(f"Unexpected img shape {tuple(img.shape)} in img_saver")

        img = img.detach().cpu().float()
        
        
        B, C, H, W = img.shape
        os.makedirs(self.root_path, exist_ok=True)

        for b in range(B):
            img_b = img[b]  # [C,H,W]
            # print("raw (before clamp):", img_b.min().item(), img_b.max().item(), img_b.mean().item(), img_b.std().item())

            # ----- 数值归一化 -----
            # 统一 clamp 到 [-1,1] 后映射到 [0,255]
            img_b = torch.clamp(img_b, -1, 1)
            # print("after clamp:", img_b.min().item(), img_b.max().item(), img_b.mean().item(), img_b.std().item())
            
            img_b = (img_b + 1.0) * 127.5
            # print("after map to 0-255 float:", img_b.min().item(), img_b.max().item(), img_b.mean().item(), img_b.std().item())
            
            img_b = img_b.clamp(0, 255).to(torch.uint8)
            # print("final uint8:", img_b.min().item(), img_b.max().item(), img_b.float().mean().item(), img_b.float().std().item())
            # ----- 维度变换：Tensor -> numpy -----
            if C == 1:
                # 单通道：灰度图 [H,W]
                img_np = img_b[0].numpy()
            else:
                # 多通道：视为 RGB [C,H,W] -> [H,W,C]，再转 BGR 给 OpenCV
                img_np = einops.rearrange(img_b, "c h w -> h w c").numpy()
                if img_np.shape[2] == 3:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            # ----- 构造文件名 -----
            if base_name is None:
                stem = f"{b:04d}"
            else:
                stem = str(base_name)

            filename = os.path.join(self.root_path, f"{stem}_{post_fix}{i_type}")
            cv2.imwrite(filename, img_np)
    
    def test_step(self, batch, batch_idx):
        # x = batch["image_PD"]       # [B,C,H,W]
        # y = batch["image_T2"]       # [B,C,H,W] 真实 T2
        # names_T1 = batch["name_PD"] # list[str]
        # names_T2 = batch["name_T2"] # list[str]
        
        # x = batch['image_T2']
        # y = batch['image_FLAIR']
        # names_T1 = batch["name_T2"] # list[str]
        # names_FLAIR = batch["name_FLAIR"] # list[str]
        
        # x = batch['image_T2']
        # y = batch['image_T1']
        # names_T2 = batch["name_T2"] # list[str]
        # names_FLAIR = batch["name_T1"] # list[str]
        
        x = batch["t1"]       # [B,C,H,W]
        y = batch["t2"]       # [B,C,H,W] 真实 T2
        names_T1 = batch["name_T1"] # list[str]
        names_T2 = batch["name_T2"] # list[str]

        B = x.size(0)

        with torch.no_grad():
            fake_y = self(x)   # T1 -> fake T2

        for i in range(B):
            # base_name = os.path.splitext(names_T1[i])[0]
            base_name = os.path.splitext(names_T2[i])[0]

            x_i      = x[i:i+1]
            fake_y_i = fake_y[i:i+1]
            real_y_i = y[i:i+1]

            # 保存 T1 原图
            # self.img_saver(x_i,      "FLAIR_origin", i_type=".png", base_name=base_name)
            # 保存 fake T2
            self.img_saver(fake_y_i, "T2_fake",   i_type=".png", base_name=base_name)
            # 保存 real T2
            # self.img_saver(real_y_i, "T2_real",   i_type=".png", base_name=base_name)

