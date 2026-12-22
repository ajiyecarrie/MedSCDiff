import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.utils as vutils
import itertools
import numpy as np
import os
from lightning import LightningModule


# ------------------------------ 核心子模块 ------------------------------
class ResBlock(nn.Module):
    """CycleGAN中的残差块（ReflectionPad + Conv + InstanceNorm + ReLU）"""
    def __init__(self, in_channels: int, apply_dp: bool = True):
        super().__init__()
        layers = [
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(True)
        ]
        if apply_dp:
            layers += [nn.Dropout(0.5)]
        layers += [
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=1),
            nn.InstanceNorm2d(in_channels)
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return x + self.net(x)


class Generator(nn.Module):
    """CycleGAN生成器（遵循论文架构：c7s1-64 → d128 → d256 → 9个ResBlock → u128 → u64 → c7s1-3）"""
    def __init__(self, in_channels: int = 3, out_channels: int = 64, apply_dp: bool = True, img_sz: int = 256):
        super().__init__()
        self.layers = []
        f = 1  # 通道数倍数
        nb_downsampling = 2  # 下采样次数（2次后通道数×4）
        nb_resblks = 6 if img_sz == 128 else 9  # 残差块数量（256×256用9个，128×128用6个）

        # 初始卷积层（c7s1-64）
        self.layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, out_channels, kernel_size=7, stride=1),
            nn.InstanceNorm2d(out_channels),
            nn.ReLU(True)
        ]

        # 下采样层（d128 → d256）
        for _ in range(nb_downsampling):
            self.layers += [
                nn.Conv2d(out_channels * f, out_channels * 2 * f, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(out_channels * 2 * f),
                nn.ReLU(True)
            ]
            f *= 2

        # 残差块（R256 × 9/6）
        for _ in range(nb_resblks):
            self.layers += [ResBlock(in_channels=out_channels * f, apply_dp=apply_dp)]

        # 上采样层（u128 → u64）
        for _ in range(nb_downsampling):
            self.layers += [
                nn.ConvTranspose2d(out_channels * f, out_channels * (f//2), kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_channels * (f//2)),
                nn.ReLU(True)
            ]
            f = f // 2

        # 输出层（c7s1-3 + Tanh）
        self.layers += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(out_channels, in_channels, kernel_size=7, stride=1),
            nn.Tanh()
        ]

        self.net = nn.Sequential(*self.layers)

    def forward(self, x):
        return self.net(x)


class Discriminator(nn.Module):
    """CycleGAN判别器（70×70 PatchGAN：C64 → C128 → C256 → C512）"""
    def __init__(self, in_channels: int = 3, out_channels: int = 64, nb_layers: int = 3):
        super().__init__()
        self.layers = []
        in_f, out_f = 1, 2

        # 初始层（无InstanceNorm）
        self.layers += [
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True)
        ]

        # 中间层（带InstanceNorm）
        for _ in range(1, nb_layers):
            self.layers += [
                nn.Conv2d(out_channels * in_f, out_channels * out_f, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(out_channels * out_f),
                nn.LeakyReLU(0.2, True)
            ]
            in_f, out_f = out_f, out_f * 2

        # 倒数第二层（步长1）
        out_f = min(2 ** nb_layers, 8)
        self.layers += [
            nn.Conv2d(out_channels * in_f, out_channels * out_f, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(out_channels * out_f),
            nn.LeakyReLU(0.2, True)
        ]

        # 输出层（1通道得分图）
        self.layers += [
            nn.Conv2d(out_channels * out_f, 1, kernel_size=4, stride=1, padding=1)
        ]

        self.net = nn.Sequential(*self.layers)

    def forward(self, x):
        return self.net(x)


class Initializer:
    """模型权重初始化器（支持normal/xavier/kaiming）"""
    def __init__(self, init_type: str = 'normal', init_gain: float = 0.02):
        self.init_type = init_type
        self.init_gain = init_gain

    def init_module(self, m):
        cls_name = m.__class__.__name__
        # 卷积/线性层初始化
        if hasattr(m, 'weight') and (cls_name.find('Conv') != -1 or cls_name.find('Linear') != -1):
            if self.init_type == 'normal':
                nn.init.normal_(m.weight.data, mean=0, std=self.init_gain)
            elif self.init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=self.init_gain)
            elif self.init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            else:
                raise ValueError(f"Unknown init type: {self.init_type}")
            if m.bias is not None:
                nn.init.constant_(m.bias.data, 0)
        # BN层初始化
        if hasattr(m, 'weight') and cls_name.find('BatchNorm2d') != -1:
            nn.init.normal_(m.weight.data, mean=1.0, std=self.init_gain)
            nn.init.constant_(m.bias.data, 0)

    def __call__(self, net):
        net.apply(self.init_module)
        return net


class ImagePool:
    """生成图像缓冲池（存储历史生成图，避免判别器过拟合）"""
    def __init__(self, pool_sz: int = 50):
        self.pool_sz = pool_sz
        self.image_pool = []
        self.nb_images = 0

    def push_and_pop(self, images):
        images_to_return = []
        for img in images:
            img = torch.unsqueeze(img, 0)  # 增加batch维度
            if self.nb_images < self.pool_sz:
                self.image_pool.append(img)
                images_to_return.append(img)
                self.nb_images += 1
            else:
                if np.random.uniform(0, 1) > 0.5:
                    # 替换缓冲池中的随机图像
                    rand_idx = np.random.randint(0, self.pool_sz)
                    temp_img = self.image_pool[rand_idx].clone()
                    self.image_pool[rand_idx] = img
                    images_to_return.append(temp_img)
                else:
                    images_to_return.append(img)
        return torch.cat(images_to_return, 0)  # 拼接成batch


class Loss:
    """CycleGAN损失计算器（包含GAN损失、循环一致性损失、身份损失）"""
    def __init__(self, loss_type: str = 'MSE', lambda_: int = 10):
        self.gan_loss = nn.MSELoss() if loss_type == 'MSE' else nn.BCEWithLogitsLoss()
        self.cycle_loss = nn.L1Loss()
        self.identity_loss = nn.L1Loss()
        self.lambda_ = lambda_  # 循环损失权重

    def discriminator_loss(self, pred_real, pred_fake):
        """判别器损失：real→1，fake→0"""
        target_real = torch.ones_like(pred_real, requires_grad=False)
        target_fake = torch.zeros_like(pred_fake, requires_grad=False)
        loss_real = self.gan_loss(pred_real, target_real)
        loss_fake = self.gan_loss(pred_fake, target_fake)
        return (loss_real + loss_fake) * 0.5

    def generator_gan_loss(self, pred_fake):
        """生成器GAN损失：让判别器认为fake→1"""
        target_real = torch.ones_like(pred_fake, requires_grad=False)
        return self.gan_loss(pred_fake, target_real)

    def generator_cycle_loss(self, real, cycle):
        """循环一致性损失：real → fake → cycle ≈ real"""
        return self.cycle_loss(real, cycle) * self.lambda_

    def generator_identity_loss(self, real, identity):
        """身份损失：real→same domain fake ≈ real（保持颜色一致性）"""
        return self.identity_loss(real, identity) * self.lambda_ * 0.5

    def total_generator_loss(self, real_A, real_B, cycle_A, cycle_B, idt_A, idt_B, pred_fake_A, pred_fake_B):
        """总生成器损失：GAN损失 + 循环损失 + 身份损失"""
        # 循环损失
        cycle_loss = self.generator_cycle_loss(real_A, cycle_A) + self.generator_cycle_loss(real_B, cycle_B)
        # GAN损失
        gan_loss_A2B = self.generator_gan_loss(pred_fake_B)  # G_A2B生成的fake_B欺骗D_B
        gan_loss_B2A = self.generator_gan_loss(pred_fake_A)  # G_B2A生成的fake_A欺骗D_A
        # 身份损失
        idt_loss_A = self.generator_identity_loss(real_A, idt_A)  # G_B2A(real_A) ≈ real_A
        idt_loss_B = self.generator_identity_loss(real_B, idt_B)  # G_A2B(real_B) ≈ real_B
        # 总损失
        g_A2B_loss = gan_loss_A2B + idt_loss_B + cycle_loss
        g_B2A_loss = gan_loss_B2A + idt_loss_A + cycle_loss
        total_g_loss = g_A2B_loss + g_B2A_loss - cycle_loss  # 避免循环损失重复计算
        return g_A2B_loss, g_B2A_loss, total_g_loss


# ------------------------------ 主CycleGAN模块 ------------------------------
class CycleGAN(LightningModule):
    """PyTorch Lightning封装的CycleGAN主类"""
    def __init__(
        self,
        save_path: str,  # 训练脚本传入的保存路径（config.hydra_path）
        img_sz: int = 256,  # 图像尺寸（从配置传入，替代原全局变量）
        in_channels: int = 3,  # 输入图像通道数（默认RGB）
        gen_out_channels: int = 64,  # 生成器初始通道数
        dis_out_channels: int = 64,  # 判别器初始通道数
        dis_nb_layers: int = 3,  # 判别器层数（PatchGAN大小）
        gen_apply_dp: bool = False,  # 生成器是否用Dropout
        init_type: str = 'normal',  # 权重初始化类型
        init_gain: float = 0.02,  # 初始化增益
        pool_sz: int = 50,  # 图像缓冲池大小
        loss_type: str = 'MSE',  # GAN损失类型（MSE/BCE）
        lambda_: int = 10,  # 循环损失权重
        d_lr: float = 2e-4,  # 判别器学习率
        g_lr: float = 2e-4,  # 生成器学习率
        beta_1: float = 0.5,  # Adam beta1
        beta_2: float = 0.999,  # Adam beta2
        epoch_decay: int = 100  # 学习率衰减起始epoch
    ):
        super().__init__()
        self.save_hyperparameters()  # 保存超参到checkpoint

        # 1. 路径与核心组件初始化
        self.save_path = save_path
        self.init = Initializer(init_type=init_type, init_gain=init_gain)
        self.loss_calculator = Loss(loss_type=loss_type, lambda_=lambda_)
        self.fake_pool_A = ImagePool(pool_sz=pool_sz)
        self.fake_pool_B = ImagePool(pool_sz=pool_sz)

        # 2. 模型定义（生成器+判别器）
        # 生成器：A→B（g_A2B）、B→A（g_B2A）
        self.g_A2B = self.init(Generator(
            in_channels=in_channels,
            out_channels=gen_out_channels,
            apply_dp=gen_apply_dp,
            img_sz=img_sz
        ))
        self.g_B2A = self.init(Generator(
            in_channels=in_channels,
            out_channels=gen_out_channels,
            apply_dp=gen_apply_dp,
            img_sz=img_sz
        ))
        # 判别器：判别A域（d_A）、判别B域（d_B）
        self.d_A = self.init(Discriminator(
            in_channels=in_channels,
            out_channels=dis_out_channels,
            nb_layers=dis_nb_layers
        ))
        self.d_B = self.init(Discriminator(
            in_channels=in_channels,
            out_channels=dis_out_channels,
            nb_layers=dis_nb_layers
        ))

        # 3. 优化器参数分组
        self.g_params = itertools.chain(self.g_A2B.parameters(), self.g_B2A.parameters())
        self.d_A_params = self.d_A.parameters()
        self.d_B_params = self.d_B.parameters()

        # 4. 示例输入（用于TensorBoard图结构可视化）
        self.example_input_array = (
            torch.randn(1, in_channels, img_sz, img_sz),
            torch.randn(1, in_channels, img_sz, img_sz)
        )

    # ------------------------------ 工具方法 ------------------------------
    @staticmethod
    def set_requires_grad(nets, requires_grad: bool = False):
        """控制模型是否需要计算梯度（训练生成器时冻结判别器）"""
        if not isinstance(nets, list):
            nets = [nets]
        for net in nets:
            for param in net.parameters():
                param.requires_grad = requires_grad

    @staticmethod
    def denormalize(tensor):
        """将归一化图像（-1~1）反转为0~1，用于保存/显示"""
        return (tensor + 1.0) / 2.0

    def save_sample_images(self, real_A, real_B, fake_B, fake_A, cycle_A, cycle_B, stage: str):
        """保存生成的样本图像到本地（save_path/epoch_xx/）"""
        save_dir = os.path.join(self.save_path, f"{stage}_samples", f"epoch_{self.current_epoch:03d}")
        os.makedirs(save_dir, exist_ok=True)

        # 构建图像网格（A域：real→fake→cycle；B域：real→fake→cycle）
        batch_size = real_A.shape[0]
        sample_idx = min(4, batch_size)  # 每次保存前4个样本
        grid_list = []
        for i in range(sample_idx):
            # A域样本链：real_A → fake_B → cycle_A
            a_chain = torch.stack([
                self.denormalize(real_A[i]),
                self.denormalize(fake_B[i]),
                self.denormalize(cycle_A[i])
            ])
            # B域样本链：real_B → fake_A → cycle_B
            b_chain = torch.stack([
                self.denormalize(real_B[i]),
                self.denormalize(fake_A[i]),
                self.denormalize(cycle_B[i])
            ])
            grid_list.append(torch.cat([a_chain, b_chain], dim=0))  # 拼接A/B链

        # 生成网格并保存
        grid = vutils.make_grid(torch.cat(grid_list, dim=0), nrow=6, padding=2)
        vutils.save_image(grid, os.path.join(save_dir, "samples.png"))
        return grid

    # ------------------------------ 前向传播 ------------------------------
    def forward(self, real_A, real_B):
        """推理阶段前向传播：输入real_A/real_B，输出fake_B/fake_A"""
        fake_B = self.g_A2B(real_A)  # A→B
        fake_A = self.g_B2A(real_B)  # B→A
        return fake_B, fake_A

    def forward_generator(self, real_A, real_B, fake_A, fake_B):
        """训练阶段生成器完整前向：计算cycle和identity图像"""
        cycle_A = self.g_B2A(fake_B)  # A→B→A（循环A）
        idt_A = self.g_B2A(real_A)    # A→A（身份A）
        cycle_B = self.g_A2B(fake_A)  # B→A→B（循环B）
        idt_B = self.g_A2B(real_B)    # B→B（身份B）
        return cycle_A, idt_A, cycle_B, idt_B

    def forward_discriminator(self, discriminator, real_data, fake_data):
        """判别器前向：计算real/fake的得分"""
        pred_real = discriminator(real_data)
        pred_fake = discriminator(fake_data)
        return pred_real, pred_fake

    # ------------------------------ 训练/验证/测试步骤 ------------------------------
    def training_step(self, batch, batch_idx, optimizer_idx):
        """训练步骤：按优化器索引分别训练生成器、D_A、D_B"""
        real_A, real_B = batch['A'], batch['B']
        fake_B, fake_A = self(real_A, real_B)

        # 1. 优化器0：训练生成器（冻结判别器）
        if optimizer_idx == 0:
            self.set_requires_grad([self.d_A, self.d_B], requires_grad=False)
            # 计算生成器完整输出（cycle + identity）
            cycle_A, idt_A, cycle_B, idt_B = self.forward_generator(real_A, real_B, fake_A, fake_B)
            # 计算生成器损失
            pred_fake_A = self.d_A(fake_A)  # D_A对fake_A的判断
            pred_fake_B = self.d_B(fake_B)  # D_B对fake_B的判断
            g_A2B_loss, g_B2A_loss, g_total_loss = self.loss_calculator.total_generator_loss(
                real_A=real_A, real_B=real_B,
                cycle_A=cycle_A, cycle_B=cycle_B,
                idt_A=idt_A, idt_B=idt_B,
                pred_fake_A=pred_fake_A, pred_fake_B=pred_fake_B
            )
            # 日志记录
            log_dict = {
                "train/g_total_loss": g_total_loss,
                "train/g_A2B_loss": g_A2B_loss,
                "train/g_B2A_loss": g_B2A_loss
            }
            self.log_dict(log_dict, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            return g_total_loss

        # 2. 优化器1：训练判别器D_A（判别A域real/fake）
        if optimizer_idx == 1:
            self.set_requires_grad(self.d_A, requires_grad=True)
            # 从缓冲池获取fake_A（避免过拟合）
            fake_A_pooled = self.fake_pool_A.push_and_pop(fake_A.detach())
            # 计算D_A损失
            pred_real_A, pred_fake_A = self.forward_discriminator(self.d_A, real_A, fake_A_pooled)
            d_A_loss = self.loss_calculator.discriminator_loss(pred_real_A, pred_fake_A)
            # 日志记录
            self.log("train/d_A_loss", d_A_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            return d_A_loss

        # 3. 优化器2：训练判别器D_B（判别B域real/fake）
        if optimizer_idx == 2:
            self.set_requires_grad(self.d_B, requires_grad=True)
            # 从缓冲池获取fake_B
            fake_B_pooled = self.fake_pool_B.push_and_pop(fake_B.detach())
            # 计算D_B损失
            pred_real_B, pred_fake_B = self.forward_discriminator(self.d_B, real_B, fake_B_pooled)
            d_B_loss = self.loss_calculator.discriminator_loss(pred_real_B, pred_fake_B)
            # 日志记录
            self.log("train/d_B_loss", d_B_loss, on_step=True, on_epoch=True, prog_bar=True, logger=True)
            return d_B_loss

    def shared_eval_step(self, batch, batch_idx, stage: str):
        """验证/测试共享步骤：计算损失+保存样本+日志"""
        real_A, real_B = batch['A'], batch['B']
        # 生成器前向
        fake_B, fake_A = self(real_A, real_B)
        cycle_A, idt_A, cycle_B, idt_B = self.forward_generator(real_A, real_B, fake_A, fake_B)
        # 判别器前向
        pred_real_A, pred_fake_A = self.forward_discriminator(self.d_A, real_A, fake_A)
        pred_real_B, pred_fake_B = self.forward_discriminator(self.d_B, real_B, fake_B)

        # 计算损失
        g_A2B_loss, g_B2A_loss, g_total_loss = self.loss_calculator.total_generator_loss(
            real_A=real_A, real_B=real_B,
            cycle_A=cycle_A, cycle_B=cycle_B,
            idt_A=idt_A, idt_B=idt_B,
            pred_fake_A=pred_fake_A, pred_fake_B=pred_fake_B
        )
        d_A_loss = self.loss_calculator.discriminator_loss(pred_real_A, pred_fake_A)
        d_B_loss = self.loss_calculator.discriminator_loss(pred_real_B, pred_fake_B)

        # 日志记录（仅epoch级）
        log_dict = {
            f"{stage}/g_total_loss": g_total_loss,
            f"{stage}/g_A2B_loss": g_A2B_loss,
            f"{stage}/g_B2A_loss": g_B2A_loss,
            f"{stage}/d_A_loss": d_A_loss,
            f"{stage}/d_B_loss": d_B_loss
        }
        self.log_dict(log_dict, on_step=False, on_epoch=True, prog_bar=True, logger=True)

        # 每epoch保存样本图像（仅在第一个batch执行，避免重复）
        if batch_idx == 0:
            # 保存本地图像
            grid = self.save_sample_images(real_A, real_B, fake_B, fake_A, cycle_A, cycle_B, stage)
            # 日志记录图像（兼容Neptune/Comet/TensorBoard）
            self.logger.log_image(
                key=f"{stage}_samples",
                images=[grid],
                caption=f"{stage}_epoch_{self.current_epoch}",
                step=self.current_epoch
            )

    def validation_step(self, batch, batch_idx):
        self.shared_eval_step(batch, batch_idx, stage="val")

    def test_step(self, batch, batch_idx):
        self.shared_eval_step(batch, batch_idx, stage="test")

    # ------------------------------ 优化器与学习率调度 ------------------------------
    def lr_lambda(self, epoch):
        """学习率调度：epoch_decay后线性衰减到0"""
        if epoch < self.hparams.epoch_decay:
            return 1.0
        else:
            return 1.0 - (epoch - self.hparams.epoch_decay) / (self.trainer.max_epochs - self.hparams.epoch_decay)

    def configure_optimizers(self):
        """配置优化器和学习率调度器"""
        # 优化器
        g_opt = torch.optim.Adam(self.g_params, lr=self.hparams.g_lr, betas=(self.hparams.beta_1, self.hparams.beta_2))
        d_A_opt = torch.optim.Adam(self.d_A_params, lr=self.hparams.d_lr, betas=(self.hparams.beta_1, self.hparams.beta_2))
        d_B_opt = torch.optim.Adam(self.d_B_params, lr=self.hparams.d_lr, betas=(self.hparams.beta_1, self.hparams.beta_2))

        # 学习率调度器
        g_sch = torch.optim.lr_scheduler.LambdaLR(g_opt, lr_lambda=self.lr_lambda)
        d_A_sch = torch.optim.lr_scheduler.LambdaLR(d_A_opt, lr_lambda=self.lr_lambda)
        d_B_sch = torch.optim.lr_scheduler.LambdaLR(d_B_opt, lr_lambda=self.lr_lambda)

        return [g_opt, d_A_opt, d_B_opt], [g_sch, d_A_sch, d_B_sch]