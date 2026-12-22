import torch

# import pytorch_lightning as pl
import lightning as pl
import torch.nn.functional as F
import torch.nn as nn
from contextlib import contextmanager
import hydra
import numpy as np
import SimpleITK as sitk
import os
import torchvision
from monai.transforms import SaveImage

from .quantize import VectorQuantizer2 as VectorQuantizer
from .model import Encoder, Decoder
from .distributions import DiagonalGaussianDistribution
from .discriminator import LPIPSWithDiscriminator
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from tqdm import tqdm

import einops
import cv2

#写入不省略
import sys
np.set_printoptions(threshold=np.inf)
torch.set_printoptions(threshold=sys.maxsize)


class VQModelInterface:
    def __init__(self) -> None:
        pass


class AutoencoderKL(pl.LightningModule):
    def __init__(
        self,
        ddconfig,
        lossconfig,
        embed_dim,
        sync_dist=False,
        save_interval=50,
        save_path=None,
        base_learning_rate=None,
        ckpt_path=None,
        ignore_keys=[],
        image_key="image",
        colorize_nlabels=None,
        monitor=None,
    ):
        super().__init__()
        # * manual optimization
        self.z_sample_ls = []
        self.z_mean_ls = []
        self.automatic_optimization = False
        self.save_interval = save_interval
        self.root_path = save_path
        self.sync_dist = sync_dist

        self.learning_rate = base_learning_rate
        self.image_key = image_key
        self.encoder = Encoder(**ddconfig)
        self.decoder = Decoder(**ddconfig)
        if lossconfig:
            self.loss = LPIPSWithDiscriminator(**lossconfig)
        assert ddconfig["double_z"]
        self.quant_conv = torch.nn.Conv2d(2*ddconfig["z_channels"], 2*embed_dim, 1)
        self.post_quant_conv = torch.nn.Conv2d(embed_dim, ddconfig["z_channels"], 1)
        self.embed_dim = embed_dim

        if colorize_nlabels is not None:
            assert isinstance(colorize_nlabels, int)
            self.register_buffer("colorize", torch.randn(3, colorize_nlabels, 1, 1))
        if monitor is not None:
            self.monitor = monitor
        if ckpt_path is not None:
            print("!!!!!!!!!!!!")
            print(f"Loading model from {ckpt_path}")
            self.init_from_ckpt(ckpt_path, ignore_keys=ignore_keys)
        else:
            pass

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

    def encode(self, x):
        h = self.encoder(x)
        moments = self.quant_conv(h)
        posterior = DiagonalGaussianDistribution(moments)
        return posterior

    def decode(self, z):
        z = self.post_quant_conv(z)
        dec = self.decoder(z)
        return dec

    def forward(self, input, sample_posterior=True):
        posterior = self.encode(input)
        if sample_posterior:
            z = posterior.sample()
        else:
            z = posterior.mode()
        dec = self.decode(z)
        return dec, posterior

    def training_step(self, batch, batch_idx):
        opt_ae, opt_disc = self.optimizers()

        inputs = batch["image"]
        reconstructions, posterior = self(inputs)

        # train encoder+decoder+logvar
        aeloss, log_dict_ae = self.loss(
            inputs,
            reconstructions,
            posterior,
            0,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="train",
        )
        opt_ae.zero_grad()
        self.manual_backward(aeloss)
        opt_ae.step()

        self.log("aeloss", aeloss, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=self.sync_dist)
        self.log_dict(log_dict_ae, prog_bar=False, logger=True, on_step=True, on_epoch=False)

        # train the discriminator
        discloss, log_dict_disc = self.loss(
            inputs,
            reconstructions,
            posterior,
            1,
            self.global_step,
            last_layer=self.get_last_layer(),
            split="train",
        )
        opt_disc.zero_grad()
        self.manual_backward(discloss)
        opt_disc.step()

        self.log("discloss", discloss, prog_bar=True, logger=True, on_step=True, on_epoch=True, sync_dist=self.sync_dist)
        self.log_dict(log_dict_disc, prog_bar=False, logger=True, on_step=True, on_epoch=False, sync_dist=self.sync_dist)

    def validation_step(self, batch, batch_idx):
        inputs = batch["image"]
        reconstructions, posterior = self(inputs)

        rec_loss = F.mse_loss(reconstructions, inputs)
    
        # 核心修复：将 log 语句移出 if 块，确保每个 epoch 都记录损失
        self.log("val/rec_loss", rec_loss, sync_dist=self.sync_dist, on_step=False, on_epoch=True)

        # 保持可视化逻辑在 if 块内，以节省计算资源
        if self.current_epoch % 10 == 0:
        # ... 你的图像可视化代码（目前是注释掉的） ...
        # 注意：如果要可视化，确保 Tensor 的形状和类型正确
            pass

    def img_saver(self, img, post_fix, i_type=".png", base_name=None):
        assert i_type in [".png", ".jpg"], "这里只支持 2D png/jpg，可自行扩展"
        assert post_fix in ["origin_x", "ae_rec", "label_x", "label_rec", "cyclegan_rec",
                            "z_sample", "xray1", "xray2", "rec"], f"unsupported post_fix: {post_fix}"

        # 统一到 [B,C,H,W]
        if img.dim() == 2:
            img = img.unsqueeze(0).unsqueeze(0)
        elif img.dim() == 3:
            img = img.unsqueeze(0)
        elif img.dim() == 4:
            pass
        else:
            raise ValueError(...)

        img = img.detach().cpu().float()
        B, C, H, W = img.shape
        os.makedirs(self.root_path, exist_ok=True)

        for b in range(B):
            img_b = img[b]  # [C,H,W]

            img_b = torch.clamp(img_b, -1, 1)
            img_b = (img_b + 1.0) * 127.5
            img_b = img_b.clamp(0, 255).to(torch.uint8)

            if C == 1:
                img_np = img_b[0].numpy()
            else:
                img_np = einops.rearrange(img_b, "c h w -> h w c").numpy()
                if img_np.shape[2] == 3:
                    img_np = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

            if base_name is None:
                stem = f"{b:04d}"
            else:
                stem = str(base_name)

            filename = os.path.join(self.root_path, f"{stem}_{post_fix}{i_type}")
            cv2.imwrite(filename, img_np)
    

    def test_step(self, batch, batch_idx):
        inputs = batch["image"]  # 获取当前批次的图像

        for idx, img in enumerate(inputs):  # 遍历每张图像
            reconstructions, posterior = self(img.unsqueeze(0))  # 单张图像的重建

            # 保存原始图像
            self.img_saver(img.unsqueeze(0), post_fix="origin_x", base_name=f"batch_{batch_idx}_img_{idx}")
            
            # 保存重建图像
            self.img_saver(reconstructions, post_fix="ae_rec", base_name=f"batch_{batch_idx}_img_{idx}")

        
    def configure_optimizers(self):
        lr = self.learning_rate
        opt_ae = torch.optim.Adam(
            list(self.encoder.parameters())
            + list(self.decoder.parameters())
            + list(self.quant_conv.parameters())
            + list(self.post_quant_conv.parameters()),
            lr=lr,
            betas=(0.5, 0.9),
        )
        opt_disc = torch.optim.Adam(self.loss.discriminator.parameters(), lr=lr, betas=(0.5, 0.9))
        return opt_ae, opt_disc

    def get_last_layer(self):
        return self.decoder.conv_out.weight

    def to_image(x):
        x = torch.clamp(x, min=-1, max=1)
        x = (x + 1) * 127.5
        # x = x.squeeze(0).permute(1, 0, 2, 3)
        x = x.type(torch.uint8)
        x = x.cpu().numpy()
        return x


class IdentityFirstStage(torch.nn.Module):
    def __init__(self, *args, vq_interface=False, **kwargs):
        self.vq_interface = vq_interface  # TODO: Should be true by default but check to not break older stuff
        super().__init__()

    def encode(self, x, *args, **kwargs):
        return x

    def decode(self, x, *args, **kwargs):
        return x

    def quantize(self, x, *args, **kwargs):
        if self.vq_interface:
            return x, None, [None, None, None]
        return x

    def forward(self, x, *args, **kwargs):
        return x


@hydra.main(version_base=None, config_path="../conf", config_name="/config/autoencoder.yaml")
def main(config):
    config = config["config"]
    model_config = config["model"]
    # ddconfig = config["model"]["params"]["ddconfig"]
    # lossconfig = config["model"]["params"]["lossconfig"]
    # print(model_config.get("params", dict()))
    model = AutoencoderKL(model_config)
    input = torch.randn((1, 1, 16, 256, 256))
    output, posterior = model(input)
    print(f"output.shape: {output.shape}")
    print(f"posterior.shape: {posterior.shape}")


if __name__ == "__main__":
    main()
