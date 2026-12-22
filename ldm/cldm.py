import torch
from .ddpm import LatentDiffusion
import torch as th
import torch.nn as nn
from monai.transforms import SaveImage
import numpy as np
import einops
import cv2

import os

import time
# from pytorch_lightning.utilities.seed import seed_everything

from .nn import (
    conv_nd,
    linear,
    zero_module,
    timestep_embedding,
)

import einops
from einops import rearrange, repeat
from torchvision.utils import make_grid
from .attention import SpatialTransformer
# from .unet import *
from .openaimodel import UNetModel, TimestepEmbedSequential, ResBlock, Downsample, AttentionBlock

from .util import log_txt_as_img, exists, instantiate_from_config,default
from .ddim import DDIMSampler

import pytorch_lightning as pl

from .RLHF import MMDLoss, FIDLoss, DiceLoss

mmdloss = MMDLoss()  # 这里的0指的是gpu的设备编号
fidloss = FIDLoss()
diceloss = DiceLoss()

import torch.nn.functional as F

from ldm.tino_ddim_2d import TiNODDIMSampler2D


def sobel2d(x: torch.Tensor) -> torch.Tensor:
    """
    x: [B, C, H, W]
    返回 2D 边缘幅值。
    """
    c = x.shape[1]

    kx = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)

    ky = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        dtype=x.dtype,
        device=x.device,
    ).view(1, 1, 3, 3)

    kx = kx.repeat(c, 1, 1, 1)
    ky = ky.repeat(c, 1, 1, 1)

    gx = F.conv2d(x, kx, padding=1, groups=c)
    gy = F.conv2d(x, ky, padding=1, groups=c)

    return torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-6)

def _set_gradient_checkpointing_for_tino(self, enabled: bool):
    old_states = []

    for module in self.modules():
        for attr_name in ["use_checkpoint", "checkpoint"]:
            if hasattr(module, attr_name):
                attr_value = getattr(module, attr_name)

                # 只改 bool 类型，避免误改函数或其他对象
                if isinstance(attr_value, bool):
                    old_states.append((module, attr_name, attr_value))
                    setattr(module, attr_name, enabled)

    return old_states


def _restore_gradient_checkpointing_for_tino(self, old_states):
    for module, attr_name, attr_value in old_states:
        setattr(module, attr_name, attr_value)


class CutLoss(nn.Module):
    def __init__(self, n_patches=256, patch_sizes=(1, 2, 4), nce_T=0.07):
        super().__init__()
        self.n_patches = n_patches
        self.patch_sizes = patch_sizes
        self.nce_T = nce_T
        self.cross_entropy_loss = nn.CrossEntropyLoss(reduction='none')

    def get_attn_cut_loss(self, ref_feat, trg_feat):
        """
        ref_feat, trg_feat: [B, N, C]
        N = H*W
        """
        loss = 0.0
        bs, res2, c = ref_feat.shape
        res = int(res2 ** 0.5)
        assert res * res == res2, f"N must be square, got N={res2}"

        # [B, N, C] -> [B, C, H, W]
        ref_map = ref_feat.reshape(bs, res, res, c).permute(0, 3, 1, 2).contiguous()
        trg_map = trg_feat.reshape(bs, res, res, c).permute(0, 3, 1, 2).contiguous()

        num_scales = 0

        for ps in self.patch_sizes:
            if ps > 1:
                ref_pool = F.avg_pool2d(ref_map, kernel_size=ps, stride=ps)
                trg_pool = F.avg_pool2d(trg_map, kernel_size=ps, stride=ps)
            else:
                ref_pool = ref_map
                trg_pool = trg_map

            # channel-wise normalize
            ref_pool = F.normalize(ref_pool, dim=1)
            trg_pool = F.normalize(trg_pool, dim=1)

            # [B, C, H, W] -> [B, HW, C]
            ref_pool = ref_pool.permute(0, 2, 3, 1).reshape(bs, -1, c)
            trg_pool = trg_pool.permute(0, 2, 3, 1).reshape(bs, -1, c)

            n_tokens = ref_pool.shape[1]
            n_select = min(self.n_patches, n_tokens)

            # 对所有 batch 用同一组 patch id，简单稳定
            patch_ids = torch.randperm(n_tokens, device=ref_pool.device)[:n_select]

            ref_sample = ref_pool[:, patch_ids, :]   # [B, S, C]
            trg_sample = trg_pool[:, patch_ids, :]   # [B, S, C]

            scale_loss = self.patch_nce_loss(ref_sample, trg_sample)
            loss = loss + scale_loss.mean()
            num_scales += 1

        return loss / max(num_scales, 1)

    def patch_nce_loss(self, ref_feat, trg_feat):
        """
        ref_feat, trg_feat: [B, S, C]
        """
        B, S, C = ref_feat.shape

        # teacher branch 不回传
        ref_feat = ref_feat.detach()

        # positive logits: [B, S, 1]
        l_pos = torch.sum(ref_feat * trg_feat, dim=-1, keepdim=True)

        # negative logits: [B, S, S]
        l_neg = torch.bmm(ref_feat, trg_feat.transpose(2, 1))

        # mask diagonal
        diagonal = torch.eye(S, device=ref_feat.device, dtype=torch.bool).unsqueeze(0)
        l_neg = l_neg.masked_fill(diagonal, -10.0)

        # [B, S, 1+S]
        logits = torch.cat([l_pos, l_neg], dim=2) / self.nce_T

        # 每个位置的正确类别都是第0列
        target = torch.zeros(B * S, dtype=torch.long, device=ref_feat.device)
        loss = self.cross_entropy_loss(logits.reshape(B * S, 1 + S), target)

        return loss.reshape(B, S)


# 这里要换成自己的条件适配器
class MC_Adapter(nn.Module):
    """ Channel attention module  from https://github.com/junfu1115/DANet/"""
    def __init__(self, in_dim):
        super(MC_Adapter, self).__init__()
        self.chanel_in = in_dim


        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)
    def forward(self,x):
        """
            inputs :
                x : input feature maps( B X C X H X W)
            returns :
                out : attention value + input feature
                attention: B X C X C
        """
        m_batchsize, C, height, width = x.size()
        proj_query = x.view(m_batchsize, C, -1)
        proj_key = x.view(m_batchsize, C, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        energy_new = torch.max(energy, -1, keepdim=True)[0].expand_as(energy)-energy
        attention = self.softmax(energy_new)
        proj_value = x.view(m_batchsize, C, -1)

        out = torch.bmm(attention, proj_value)
        out = out.view(m_batchsize, C, height, width)

        out = self.gamma*out + x
        return out
class DualCondFusion(nn.Module):
    """
    用于融合两路条件特征：源域图像特征 + 掩码特征
    1) 先用 DWFF 风格的 multi-branch gating 在分支维度上做加权融合
    2) 再用 MC_Adapter 在通道维上做自注意力增强
    """
    def __init__(self, in_channels, reduction=8, bias=False):
        super().__init__()
        self.height = 2  # 两个分支：img / mask

        # ---- DWFF 部分：通道压缩 + 分支权重生成 ----
        d = max(int(in_channels // reduction), 4)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(in_channels, d, kernel_size=1, padding=0, bias=bias),
            nn.BatchNorm2d(d),
            nn.LeakyReLU(0.2)
        )
        # 对每个分支生成一份通道权重
        self.fcs = nn.ModuleList([
            nn.Conv2d(d, in_channels, kernel_size=1, stride=1, bias=bias)
            for _ in range(self.height)
        ])
        self.branch_softmax = nn.Softmax(dim=1)  # 在分支维 softmax

        # ---- MC_Adapter 部分：通道注意力 ----
        self.channel_attn = MC_Adapter(in_dim=in_channels)

    def forward(self, feat_img, feat_mask):
        """
        feat_img: [B, C, H, W]
        feat_mask: [B, C, H, W]
        return: 融合后的特征 [B, C, H, W]
        """
        B, C, H, W = feat_img.shape

        # 1) 拼成 [B, height, C, H, W]
        inp_feats = torch.stack([feat_img, feat_mask], dim=1)  # [B, 2, C, H, W]

        # 2) 粗融合 U = sum_i F_i
        feats_U = inp_feats.sum(dim=1)        # [B, C, H, W]

        # 3) global pooling + conv_du 得到融合状态 Z
        feats_S = self.avg_pool(feats_U)      # [B, C, 1, 1]
        feats_Z = self.conv_du(feats_S)       # [B, d, 1, 1]

        # 4) 为每个分支生成通道权重 logits
        attn_vectors = [fc(feats_Z) for fc in self.fcs]           # 2 × [B, C, 1,1]
        attn_vectors = torch.cat(attn_vectors, dim=1)             # [B, 2*C,1,1]
        attn_vectors = attn_vectors.view(B, self.height, C, 1, 1) # [B,2,C,1,1]

        # 5) 在分支维做 softmax，得到每个通道在两个分支上的权重
        attn_vectors = self.branch_softmax(attn_vectors)          # [B,2,C,1,1]

        # 6) 按分支权重加权融合
        fused = (inp_feats * attn_vectors).sum(dim=1)             # [B,C,H,W]

        # 7) 通道注意力增强（MC_Adapter）
        fused = self.channel_attn(fused)                          # [B,C,H,W]

        return fused

#--------------------------------------------->LDRM and Multi-Condition Adapter
# 这个UNet不用改
class ControlledUnetModel(UNetModel):

    def forward(self, x, timesteps=None, context=None, control=None, only_mid_control=False, **kwargs):
        hs = []
        with torch.no_grad():
            t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
            emb = self.time_embed(t_emb)
            h = x.type(self.dtype)
            for module in self.input_blocks:
                h = module(h, emb, context)
                hs.append(h)
            h = self.middle_block(h, emb, context)
        
        if control is not None:
            assert len(control) > 0, "CONTROL branch active but control list is empty!"


        if control is not None:
            h += control.pop()

        for i, module in enumerate(self.output_blocks):
            if only_mid_control or control is None:
                h = torch.cat([h, hs.pop()], dim=1)
            else:
                h = torch.cat([h, hs.pop() + control.pop()], dim=1)
            h = module(h, emb, context)

        h = h.type(x.dtype)
        return self.out(h)

# 这个ControlNet也不用改
class ControlNet(nn.Module):
    def __init__(
            self,
            in_channels,
            hint_channels,
            num_res_blocks,
            attention_resolutions,
            image_size=512,   # yuanshi512  xiaorong
            model_channels=160,
            dropout=0,
            channel_mult=(1, 2, 4, 8),
            conv_resample=True,
            dims=2,
            use_checkpoint=False,
            use_fp16=False,
            num_heads=-1,
            num_head_channels=-1,
            num_heads_upsample=-1,
            use_scale_shift_norm=False,
            resblock_updown=False,
            use_new_attention_order=False,
            use_spatial_transformer=False,  # custom transformer support
            transformer_depth=1,  # custom transformer support
            context_dim=None,  # custom transformer support
            n_embed=None,  # custom support for prediction of discrete ids into codebook of first stage vq model
            legacy=True,
            disable_self_attentions=None,
            num_attention_blocks=None,
            disable_middle_self_attn=False,
            use_linear_in_transformer=False,
            bl_condition_num = 1,  # xiaorong wo/mask
            bl_condition_channel = [1,1],
            with_condition_attention = True,
            with_gamma = True
    ):
        super().__init__()

        ###TODO:added by baolu
        self.bl_condition_num = bl_condition_num
        self.bl_condition_channel = bl_condition_channel
        self.with_condition_attentation = with_condition_attention
        self.with_gamma = with_gamma
        self.model_channels = model_channels
        self.image_size = image_size
        if self.with_condition_attentation == True:
            self.condition_attn = MC_Adapter(in_dim = self.model_channels * self.bl_condition_num)
            # 打印验证：160×2=320（符合预期）
            print(f"condition_attn输入维度: {self.model_channels * self.bl_condition_num}")
            
        self.cond_fusion = DualCondFusion(in_channels=model_channels, reduction=8)
        # if self.with_gamma == True:
        #     self.gamma = nn.Parameter(torch.randn(320,32,32),requires_grad=True)
        #     # self.gamma = nn.Parameter(torch.randn(160,4,4),requires_grad=True)
        #     print(f"gamma形状: {self.gamma.shape}")  # 应输出(160, 4, 4)（image_size=32时）
        # if self.with_gamma == True:
        #     # gamma尺寸 = 输入图像尺寸 / 8（ControlNet下采样比例）
        #     gamma_h, gamma_w = self.image_size // 8, self.image_size // 8
        #     self.gamma = nn.Parameter(torch.randn(self.model_channels, gamma_h, gamma_w), requires_grad=True)
        #     print(f"gamma形状: {self.gamma.shape}")  # 应输出(160, 4, 4)（image_size=32时）
        if self.with_gamma:
            gamma_h, gamma_w = self.image_size // 8, self.image_size // 8  # ControlNet 下采样 3 次：32 -> 4
            self.gamma = nn.Parameter(
                torch.randn(self.model_channels, gamma_h, gamma_w),
                requires_grad=True
            )

        if use_spatial_transformer:
            assert context_dim is not None, 'Fool!! You forgot to include the dimension of your cross-attention conditioning...'

        if context_dim is not None:
            assert use_spatial_transformer, 'Fool!! You forgot to use the spatial transformer for your cross-attention conditioning...'
            from omegaconf.listconfig import ListConfig
            if type(context_dim) == ListConfig:
                context_dim = list(context_dim)

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        if num_heads == -1:
            assert num_head_channels != -1, 'Either num_heads or num_head_channels has to be set'

        if num_head_channels == -1:
            assert num_heads != -1, 'Either num_heads or num_head_channels has to be set'

        self.dims = dims
        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        if isinstance(num_res_blocks, int):
            self.num_res_blocks = len(channel_mult) * [num_res_blocks]
        else:
            if len(num_res_blocks) != len(channel_mult):
                raise ValueError("provide num_res_blocks either as an int (globally constant) or "
                                 "as a list/tuple (per-level) with the same length as channel_mult")
            self.num_res_blocks = num_res_blocks
        if disable_self_attentions is not None:
            # should be a list of booleans, indicating whether to disable self-attention in TransformerBlocks or not
            assert len(disable_self_attentions) == len(channel_mult)
        if num_attention_blocks is not None:
            assert len(num_attention_blocks) == len(self.num_res_blocks)
            assert all(map(lambda i: self.num_res_blocks[i] >= num_attention_blocks[i], range(len(num_attention_blocks))))
            print(f"Constructor of UNetModel received num_attention_blocks={num_attention_blocks}. "
                  f"This option has LESS priority than attention_resolutions {attention_resolutions}, "
                  f"i.e., in cases where num_attention_blocks[i] > 0 but 2**i not in attention_resolutions, "
                  f"attention will still not be set.")

        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.predict_codebook_ids = n_embed is not None

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        self.input_blocks = nn.ModuleList(
            [
                TimestepEmbedSequential(
                    conv_nd(dims, in_channels, model_channels, 3, padding=1)
                )
            ]
        )
        self.zero_convs = nn.ModuleList([self.make_zero_conv(model_channels)])

        # print("开始input_hint_block")
        if self.bl_condition_num == 1:
            self.input_hint_block = TimestepEmbedSequential(
                #conv_nd(dims, bl_condition_channel, 16, 3, padding=1),
                conv_nd(dims, bl_condition_channel[0], 16, 3, padding=1),###########################################################
                nn.SiLU(),
                conv_nd(dims, 16, 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 32, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 32, 32, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 32, 96, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 96, 96, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 96, 256, 3, padding=1, stride=2),
                nn.SiLU(),
                zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
            )
        elif self.bl_condition_num == 2:
            self.input_hint_block_1 = TimestepEmbedSequential(
                conv_nd(dims, bl_condition_channel[0], 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 32, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 32, 32, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 32, 96, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 96, 96, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 96, 256, 3, padding=1, stride=2),
                nn.SiLU(),
                zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
            )
            self.input_hint_block_2 = TimestepEmbedSequential(
                conv_nd(dims, bl_condition_channel[1], 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 32, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 32, 32, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 32, 96, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 96, 96, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 96, 256, 3, padding=1, stride=2),
                nn.SiLU(),
                zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
            )
        elif self.bl_condition_num == 3:
            self.input_hint_block_1 = TimestepEmbedSequential(
                conv_nd(dims, bl_condition_channel[0], 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 32, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 32, 32, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 32, 96, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 96, 96, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 96, 256, 3, padding=1, stride=2),
                nn.SiLU(),
                zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
            )
            self.input_hint_block_2 = TimestepEmbedSequential(
                conv_nd(dims, bl_condition_channel[1], 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 32, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 32, 32, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 32, 96, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 96, 96, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 96, 256, 3, padding=1, stride=2),
                nn.SiLU(),
                zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
            )
            self.input_hint_block_3 = TimestepEmbedSequential(
                conv_nd(dims, bl_condition_channel[2], 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 16, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 16, 32, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 32, 32, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 32, 96, 3, padding=1, stride=2),
                nn.SiLU(),
                conv_nd(dims, 96, 96, 3, padding=1),
                nn.SiLU(),
                conv_nd(dims, 96, 256, 3, padding=1, stride=2),
                nn.SiLU(),
                zero_module(conv_nd(dims, 256, model_channels, 3, padding=1))
            )

        self._feature_size = model_channels
        input_block_chans = [model_channels]
        ch = model_channels
        ds = 1
        for level, mult in enumerate(channel_mult):
            for nr in range(self.num_res_blocks[level]):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = mult * model_channels
                if ds in attention_resolutions:
                    if num_head_channels == -1:
                        dim_head = ch // num_heads
                    else:
                        num_heads = ch // num_head_channels
                        dim_head = num_head_channels
                    if legacy:
                        # num_heads = 1
                        dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
                    if exists(disable_self_attentions):
                        disabled_sa = disable_self_attentions[level]
                    else:
                        disabled_sa = False

                    if not exists(num_attention_blocks) or nr < num_attention_blocks[level]:
                        layers.append(
                            AttentionBlock(
                                ch,
                                use_checkpoint=use_checkpoint,
                                num_heads=num_heads,
                                num_head_channels=dim_head,
                                use_new_attention_order=use_new_attention_order,
                            ) if not use_spatial_transformer else SpatialTransformer(
                                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                                disable_self_attn=disabled_sa, use_linear=use_linear_in_transformer,
                                use_checkpoint=use_checkpoint
                            )
                        )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self.zero_convs.append(self.make_zero_conv(ch))
                self._feature_size += ch
                input_block_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(
                            ch, conv_resample, dims=dims, out_channels=out_ch
                        )
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                self.zero_convs.append(self.make_zero_conv(ch))
                ds *= 2
                self._feature_size += ch

        if num_head_channels == -1:
            dim_head = ch // num_heads
        else:
            num_heads = ch // num_head_channels
            dim_head = num_head_channels
        if legacy:
            # num_heads = 1
            dim_head = ch // num_heads if use_spatial_transformer else num_head_channels
        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=dim_head,
                use_new_attention_order=use_new_attention_order,
            ) if not use_spatial_transformer else SpatialTransformer(  # always uses a self-attn
                ch, num_heads, dim_head, depth=transformer_depth, context_dim=context_dim,
                disable_self_attn=disable_middle_self_attn, use_linear=use_linear_in_transformer,
                use_checkpoint=use_checkpoint
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self.middle_block_out = self.make_zero_conv(ch)
        self._feature_size += ch

    def make_zero_conv(self, channels):
        return TimestepEmbedSequential(zero_module(conv_nd(self.dims, channels, channels, 1, padding=0)))

    def forward(self, x, hint, timesteps, context, **kwargs):
        
        
        t_emb = timestep_embedding(timesteps, self.model_channels, repeat_only=False)
        emb = self.time_embed(t_emb)

        ###TODO:added by baolu
        if self.bl_condition_num == 1:
            guided_hint = self.input_hint_block(hint, emb, context)

        elif self.bl_condition_num == 2:
            hint_1 = hint[:,0:self.bl_condition_channel[0],:,:]
            # print("hint_1")
            hint_2 = hint[:,self.bl_condition_channel[0]:self.bl_condition_channel[0]+self.bl_condition_channel[1],:,:]
            # print("hint_2")

            guided_hint_1 = self.input_hint_block_1(hint_1, emb, context)
            guided_hint_2 = self.input_hint_block_2(hint_2, emb, context)
            # print(f"guided_hint_1形状: {guided_hint_1.shape}")  # 应输出(bs, 320, 4, 4)
            # print(f"guided_hint_2形状: {guided_hint_2.shape}")  # 应输出(bs, 320, 4, 4)

            guided_hint = guided_hint_1 + guided_hint_2
            # print(f"双模态叠加后通道数: {guided_hint.shape[1]}")  # 应输出320（160×2）
            
            # guided_hint = self.cond_fusion(guided_hint_1, guided_hint_2)
            # print(f"双模态叠加后通道数: {guided_hint.shape[1]}")  # 应输出320（160×2）
            
            # if self.with_condition_attentation == True:
            #     guided_hint_cat = torch.cat((guided_hint_1,guided_hint_2),dim=1)
            #     guided_hint_cat_after_attn = self.condition_attn(guided_hint_cat)
            #     guided_hint_1 = guided_hint_cat_after_attn[:,0:320,:,:]
            #     guided_hint_2 = guided_hint_cat_after_attn[:,320:640,:,:]
            #     # guided_hint_3 = guided_hint_cat_after_attn[:,640:960,:,:]

            # if self.with_gamma == True:
            #     bs = hint.shape[0]
            #     gamma = self.gamma.repeat(bs,1,1,1)
            #     guided_hint = guided_hint_1 + guided_hint_2 + gamma
            # else:
            #     guided_hint = guided_hint_1 + guided_hint_2
        
        elif self.bl_condition_num == 3:
            hint_1 = hint[:,0:self.bl_condition_channel[0],:,:]
            hint_2 = hint[:,self.bl_condition_channel[0]:self.bl_condition_channel[0]+self.bl_condition_channel[1],:,:]
            hint_3 = hint[:,self.bl_condition_channel[0]+self.bl_condition_channel[1]:self.bl_condition_channel[0]+self.bl_condition_channel[1]+self.bl_condition_channel[2],:,:]

            guided_hint_1 = self.input_hint_block_1(hint_1, emb, context)
            guided_hint_2 = self.input_hint_block_2(hint_2, emb, context)
            guided_hint_3 = self.input_hint_block_3(hint_3, emb, context)

            #320
            if self.with_condition_attentation == True:
                guided_hint_cat = torch.cat((guided_hint_1,guided_hint_2,guided_hint_3),dim=1)
                guided_hint_cat_after_attn = self.condition_attn(guided_hint_cat)
                guided_hint_1 = guided_hint_cat_after_attn[:,0:320,:,:]
                guided_hint_2 = guided_hint_cat_after_attn[:,320:640,:,:]
                guided_hint_3 = guided_hint_cat_after_attn[:,640:960,:,:]


            if self.with_gamma == True:
                bs = hint.shape[0]
                gamma = self.gamma.repeat(bs,1,1,1)
                guided_hint = guided_hint_1 + guided_hint_2 + guided_hint_3 + gamma
            else:
                guided_hint = guided_hint_1 + guided_hint_2 + guided_hint_3 


        #guided_hint = self.input_hint_block(hint, emb, context)

        outs = []

        h = x.type(self.dtype)
        for module, zero_conv in zip(self.input_blocks, self.zero_convs):
            if guided_hint is not None:
                h = module(h, emb, context)
                h += guided_hint
                guided_hint = None
            else:
                h = module(h, emb, context)
            outs.append(zero_conv(h, emb, context))

        h = self.middle_block(h, emb, context)
        outs.append(self.middle_block_out(h, emb, context))

        return outs


class ControlLDM(LatentDiffusion):

    def __init__(self, control_stage_config, control_key, only_mid_control, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.control_model = instantiate_from_config(control_stage_config)
        self.control_key = control_key
        self.only_mid_control = only_mid_control
        self.control_scales = [1.0] * 13
        self.force_null_conditioning = False
        self.text_proj = nn.Linear(512, 768)
        self.mmdloss = MMDLoss(0)  # 这里的0指的是gpu的设备编号
        self.fidloss = FIDLoss(0)
        self.diceloss = DiceLoss()
        
        ###TODO:CUT LOSS
        self.cut_loss = CutLoss(n_patches=256, patch_sizes=(1, 2, 4), nce_T=0.07)
        self.lambda_cut = 0.05

    ###TODO:jinlong:  added loss of Dice
    def extract_mask_from_image(self, img, thresh=0.6):
        """
        img: [B, C, H, W]，[-1,1] 或 [0,1]
        返回: [B, 1, H, W]，0/1 掩码 (float)
        """
        # 先转换到 [0,1]
        img01 = (img.clamp(-1, 1) + 1.0) / 2.0

        # 如果是多通道，取灰度/第一个通道
        if img01.shape[1] > 1:
            # 灰度：简单平均或权重平均
            gray = img01.mean(dim=1, keepdim=True)
        else:
            gray = img01

        # 二值化
        mask = (gray > thresh).float()
        return mask

    def shared_step(self, batch, **kwargs):
        # t0 = time.time()
        x, c = self.get_input(batch, self.first_stage_key)
        #add the detection loss
        loss, loss_dict, x_noisy, model_output, t = self(x, c)
        # t1 = time.time()
        # print("DEBUG step diffusion only:", t1 - t0)
        
        # 生成 latent 的预测 x0（取决于 parameterization, 这里假设是 eps 模式）
        img_x = x_noisy - model_output
        
        # decode 当前生成图像
        with torch.no_grad():
            gen_img = self.decode_first_stage(img_x)  # [B, C, H, W]，[-1,1]
            
        gen_mask = self.extract_mask_from_image(gen_img, thresh=0.6)  # [B,1,H,W]
        
        mask_bhwc = batch["mask_cond"]  # [B,H,W,1]
        if isinstance(mask_bhwc, torch.Tensor):
            mask_bhwc = mask_bhwc.to(self.device)
        else:
            mask_bhwc = torch.from_numpy(mask_bhwc).to(self.device)
        gt_mask = einops.rearrange(mask_bhwc, "b h w c -> b c h w").float()  # [B,1,H,W]

        # 如果 mask 原本是 [0,1] 实数，可保持；如果是 [-1,1]，需要转换到 [0,1] 再做 Dice
        gt_mask = (gt_mask.clamp(-1, 1) + 1.0) / 2.0
        gt_mask = (gt_mask > 0.5).float()
        
        # img_x = x_noisy-model_output
        # step = loss[4].item()
        step = getattr(self, "global_step", 0)

        ###TODO:jinlong: 加入Dice或者其他的损失
        # t2 = time.time()
        mmd_loss = self.mmd_cal(batch, c, img_x, **kwargs)
        # t3 = time.time()
        dice_loss = self.diceloss(gen_mask, gt_mask)
        # t4 = time.time()
        # print("DEBUG MMD:", t3 - t2, "Dice:", t4 - t3)

        ###TODO:jinlong: 先试试几个损失直接相加，且权重都设置为1
        
        scale_mmd = 0.01
        scale_dice = 0.05
        
        base_loss = loss
        total_loss =base_loss

        #TODO:消融实验
        if step<=500:
            # total_loss = base_loss + mmd_loss*scale_mmd + fid_loss*scale_fid
            # print('step: ', step, 'mmd_loss :  ', mmd_loss.item()*scale_mmd, 'fid_loss :  ', fid_loss.item()*scale_fid)
            total_loss = base_loss + mmd_loss*scale_mmd + dice_loss*scale_dice
            print('step: ', step, 'mmd_loss :  ', mmd_loss.item()*scale_mmd, 'dice_loss :  ', dice_loss.item()*scale_dice)
        else:
            total_loss = base_loss

        return (total_loss,loss_dict)

    ###TODO:修改第一个强化学习指标（计划用MMD，所以先不用改）
    def mmd_cal(self, batch, cond, img_x, **kwargs):
        # batch_size=2
        N=4
        z, c = self.get_input(batch, self.first_stage_key, bs=N)
        mmd_loss = mmdloss(img_x, z)

        return mmd_loss

    ###TODO:修改第二个强化学习指标（计划用Dice）
    def fid_cal(self, batch, cond, img_x, **kwargs):
        N = 4  
        z, c = self.get_input(batch, self.first_stage_key, bs=N)
        fid_loss = self.fidloss(img_x, z)  # 替换为你的fidloss实例名

        return fid_loss

    def p_losses(self, x_start, cond, t, noise=None):
        noise = default(noise, lambda: torch.randn_like(x_start))
        x_noisy = self.q_sample(x_start=x_start, t=t, noise=noise)
        model_output = self.apply_model(x_noisy, t, cond)

        loss_dict = {}
        prefix = 'train' if self.training else 'val'

        if self.parameterization == "x0":
            target = x_start
        elif self.parameterization == "eps":
            target = noise
        elif self.parameterization == "v":
            target = self.get_v(x_start, noise, t)
        else:
            raise NotImplementedError()

        loss_simple = self.get_loss(model_output, target, mean=False).mean([1, 2, 3])
        loss_dict.update({f'{prefix}/loss_simple': loss_simple.mean()})

        logvar_t = self.logvar[t].to(self.device)
        loss = loss_simple / torch.exp(logvar_t) + logvar_t
        # loss = loss_simple / torch.exp(self.logvar) + self.logvar
        if self.learn_logvar:
            loss_dict.update({f'{prefix}/loss_gamma': loss.mean()})
            loss_dict.update({'logvar': self.logvar.data.mean()})

        loss = self.l_simple_weight * loss.mean()

        loss_vlb = self.get_loss(model_output, target, mean=False).mean(dim=(1, 2, 3))
        loss_vlb = (self.lvlb_weights[t] * loss_vlb).mean()
        loss_dict.update({f'{prefix}/loss_vlb': loss_vlb})
        loss += (self.original_elbo_weight * loss_vlb)
        loss_dict.update({f'{prefix}/loss': loss})

        # return loss, loss_dict
        return loss, loss_dict, x_noisy, model_output, t


    @torch.no_grad()
    def get_input(self, batch, k, bs=None, *args, **kwargs):
        x, c = super().get_input(batch, self.first_stage_key, *args, **kwargs)
        if c is not None and hasattr(self, 'text_proj'):
            c = self.text_proj(c)  # -> [B, N, 768]
        control = batch[self.control_key]
        if bs is not None:
            control = control[:bs]
        control = control.to(self.device)
        control = einops.rearrange(control, 'b h w c -> b c h w')
        control = control.to(memory_format=torch.contiguous_format).float()
        return x, dict(c_crossattn=[c], c_concat=[control])

    def apply_model(self, x_noisy, t, cond, *args, **kwargs):
        print("TRAIN BRANCH:", "CONTROL" if cond.get("c_concat") is not None else "NO_CONTROL")
        assert isinstance(cond, dict)
        diffusion_model = self.model.diffusion_model

        cond_txt = torch.cat(cond['c_crossattn'], 1)

        if cond['c_concat'] is None:
            eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt, control=None, only_mid_control=self.only_mid_control)
        else:
            control = self.control_model(x=x_noisy, hint=torch.cat(cond['c_concat'], 1), timesteps=t, context=cond_txt)
            # print("AFTER control_model, type:", type(control))
            # print("AFTER control_model, len:", len(control))
            # print("AFTER control_model, shapes:",
            #     [(u.shape[1], u.shape[-1]) for u in control])
            # raise RuntimeError("STOP HERE")
            
            if len(self.control_scales) != len(control):
                # 动态对齐，防止静默截断
                self.control_scales = [1.0] * len(control)
            # control = [c * self.control_scales[i] for i, c in enumerate(control)]

            control = [c * scale for c, scale in zip(control, self.control_scales)]
            eps = diffusion_model(x=x_noisy, timesteps=t, context=cond_txt, control=control, only_mid_control=self.only_mid_control)
            print("x_noisy", x_noisy.shape,
                "hint", torch.cat(cond["c_concat"],1).shape,
                "len(control_outs)", len(control),
                "len(scales)", len(self.control_scales))
            print("control chans tail", [t.shape[1] for t in control][-5:])


        return eps

    def decode_first_stage_grad(self, z):
        """
        TiNO 优化时需要梯度，不能用原来的 no_grad decode_first_stage。
        """
        z = z / self.scale_factor
        out = self.first_stage_model.decode(z)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out
    
    @torch.no_grad()
    def get_unconditional_conditioning(self, N):
        return self.get_learned_conditioning([""] * N)

    @torch.no_grad()
    def log_images(self, batch, N=4, n_row=2, sample=False, ddim_steps=50, ddim_eta=0.0, return_keys=None,
                   quantize_denoised=True, inpaint=True, plot_denoise_rows=False, plot_progressive_rows=True,
                   plot_diffusion_rows=False, unconditional_guidance_scale=9.0, unconditional_guidance_label=None,
                   use_ema_scope=True,
                   **kwargs):
        use_ddim = ddim_steps is not None

        log = dict()
        z, c = self.get_input(batch, self.first_stage_key, bs=N)
        c_cat, c = c["c_concat"][0][:N], c["c_crossattn"][0][:N]
        N = min(z.shape[0], N)
        n_row = min(z.shape[0], n_row)
        log["reconstruction"] = self.decode_first_stage(z)
        log["control"] = c_cat * 2.0 - 1.0
        log["conditioning"] = log_txt_as_img((256, 256), batch[self.cond_stage_key], size=16)

        if plot_diffusion_rows:
            # get diffusion row
            diffusion_row = list()
            z_start = z[:n_row]
            for t in range(self.num_timesteps):
                if t % self.log_every_t == 0 or t == self.num_timesteps - 1:
                    t = repeat(torch.tensor([t]), '1 -> b', b=n_row)
                    t = t.to(self.device).long()
                    noise = torch.randn_like(z_start)
                    z_noisy = self.q_sample(x_start=z_start, t=t, noise=noise)
                    diffusion_row.append(self.decode_first_stage(z_noisy))

            diffusion_row = torch.stack(diffusion_row)  # n_log_step, n_row, C, H, W
            diffusion_grid = rearrange(diffusion_row, 'n b c h w -> b n c h w')
            diffusion_grid = rearrange(diffusion_grid, 'b n c h w -> (b n) c h w')
            diffusion_grid = make_grid(diffusion_grid, nrow=diffusion_row.shape[0])
            log["diffusion_row"] = diffusion_grid

        if sample:
            # get denoise row
            samples, z_denoise_row = self.sample_log(cond={"c_concat": [c_cat], "c_crossattn": [c]},
                                                     batch_size=N, ddim=use_ddim,
                                                     ddim_steps=ddim_steps, eta=ddim_eta)
            x_samples = self.decode_first_stage(samples)
            log["samples"] = x_samples
            if plot_denoise_rows:
                denoise_grid = self._get_denoise_row_from_list(z_denoise_row)
                log["denoise_row"] = denoise_grid

        if unconditional_guidance_scale > 1.0:
            uc_cross = self.get_unconditional_conditioning(N)
            uc_cat = c_cat  # torch.zeros_like(c_cat)
            uc_full = {"c_concat": [uc_cat], "c_crossattn": [uc_cross]}
            samples_cfg, _ = self.sample_log(cond={"c_concat": [c_cat], "c_crossattn": [c]},
                                             batch_size=N, ddim=use_ddim,
                                             ddim_steps=ddim_steps, eta=ddim_eta,
                                             unconditional_guidance_scale=unconditional_guidance_scale,
                                             unconditional_conditioning=uc_full,
                                             )
            x_samples_cfg = self.decode_first_stage(samples_cfg)
            log[f"samples_cfg_scale_{unconditional_guidance_scale:.2f}"] = x_samples_cfg

        return log

    @torch.no_grad()
    def sample_log(self, cond, batch_size, ddim, ddim_steps, **kwargs):
        ddim_sampler = DDIMSampler(self)
        b, c, h, w = cond["c_concat"][0].shape
        shape = (self.channels, h // 8, w // 8)
        samples, intermediates = ddim_sampler.sample(ddim_steps, batch_size, shape, cond, verbose=False, **kwargs)
        return samples, intermediates

    def configure_optimizers(self):
        lr = self.learning_rate
        params = list(self.control_model.parameters())
        if not self.sd_locked:
            params += list(self.model.diffusion_model.output_blocks.parameters())
            params += list(self.model.diffusion_model.out.parameters())
        opt = torch.optim.AdamW(params, lr=lr)
        return opt

    def low_vram_shift(self, is_diffusing):
        if is_diffusing:
            self.model = self.model.cuda()
            self.control_model = self.control_model.cuda()
            self.first_stage_model = self.first_stage_model.cpu()
            self.cond_stage_model = self.cond_stage_model.cpu()
        else:
            self.model = self.model.cpu()
            self.control_model = self.control_model.cpu()
            self.first_stage_model = self.first_stage_model.cuda()
            self.cond_stage_model = self.cond_stage_model.cuda()
    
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
    
    def _cond_for_sampler(self, cond):
        """
        将 get_input 返回的 cond（dict of list[tensor]）
        转成 DDIMSampler.sample 期望的 cond（dict of tensor）。
        """
        if isinstance(cond, dict):
            out = {}
            for k, v in cond.items():
                if isinstance(v, list):
                    # 训练时格式是 [tensor]，这里取第一个
                    out[k] = v[0]
                else:
                    out[k] = v
            return out
        else:
            # 纯 tensor 的情况，直接返回
            return cond
    
    
    def get_input_image_only(self, batch, k, bs=None, *args, **kwargs):
        x, _ = super().get_input(batch, self.first_stage_key, *args, **kwargs)

        control = batch[self.control_key]
        if bs is not None:
            control = control[:bs]
        control = control.to(self.device)
        control = einops.rearrange(control, 'b h w c -> b c h w')
        control = control.to(memory_format=torch.contiguous_format).float()

        # 关键：不返回 c_crossattn
        return x, dict(c_concat=[control])

    
    
    # def test_step(self, batch, batch_idx):
    #     # 1) 原始图像 + AE 重建
    #     # 假设 LatentDiffusion.get_input 支持 return_first_stage_outputs=True，返回 (_, c, x_img, x_rec)
    #     _, cond_train, x_img, x_rec = super().get_input(
    #         batch,
    #         self.first_stage_key,
    #         return_first_stage_outputs=True
    #     )  # x_img, x_rec: [B,C,H,W]
    #     # if "c_crossattn" not in cond:
    #     #     cond["c_crossattn"] = [None]
    #     # 2) Control 条件（和训练时一样）
    #     x, cond = self.get_input(batch, self.first_stage_key)  # x: [B,C,H,W], cond: dict(c_crossattn=[...], c_concat=[...])
    #     # x, cond = self.get_input_image_only(batch, self.first_stage_key)
        
    #     B, C, H, W = x.shape
    #     shape = (B, C, H, W)
    #     # B = x.shape[0]
    #     # H = self.image_size
    #     # W = self.image_size
    #     # # shape = (self.channels, H // 8, W // 8)  # latent 形状，一般是 (4, H/8, W/8)
    #     # shape = (self.batch_size, self.channels, self.image_size, self.image_size)

    #     # 3) 用 DDIMSampler 生成 ControlLDM 重建 latent
    #     ddim_sampler = DDIMSampler(self)

    #     samples, _ = ddim_sampler.sample(
    #         S=50,
    #         batch_size=B,
    #         shape=shape,
    #         conditioning=cond,   # 注意：这里 cond 仍是 dict of list[tensor]，你已经在 ddim.py 里兼容过了
    #         verbose=False,
    #         eta=0.0,
    #     )

    #     reconstructions = self.decode_first_stage(samples)  # [B,C,H,W]

    #     print("x_img:", x_img.min().item(), x_img.max().item())
    #     print("x_rec:", x_rec.min().item(), x_rec.max().item())
    #     print("rec  :", reconstructions.min().item(), reconstructions.max().item())

    #     # 4) 从 batch 里拿原始文件名
    #     # 假设 dataset_cldm 返回了 "target_path"
    #     paths = batch["target_path"]  # list[str]，长度 B

    #     for i in range(B):
    #         base_name = os.path.splitext(os.path.basename(paths[i]))[0]  # "xxx.nii.gz" -> "xxx"

    #         x_i   = x_img[i:i+1]          # [1,C,H,W]
    #         xr_i  = x_rec[i:i+1]          # [1,C,H,W]
    #         rec_i = reconstructions[i:i+1]

    #         # 5) 保存三种图像：文件名 = base_name + "_" + 后缀
    #         self.img_saver(x_i,   "origin_x", i_type=".png", base_name=base_name)
    #         self.img_saver(xr_i,  "ae_rec",   i_type=".png", base_name=base_name)
    #         self.img_saver(rec_i, "rec",      i_type=".png", base_name=base_name)

    #     return {}

    def tino_sample_batch(
        self,
        batch,
        ddim_steps: int = 50,
        opt_steps: int = 5,
        use_target_loss: bool = False,
        source_init: bool = False,
        lambda_edge: float = 1.0,
        lambda_pixel: float = 0.0,
        lambda_noise: float = 1e-4,
    ):
        """
        TiNO-style 2D MRI-to-CT sampling/refinement。

        use_target_loss=False:
            更适合真实测试，不使用 CT label，只用 source MRI / mask 做结构约束。

        use_target_loss=True:
            会使用 target CT，适合作为验证集上限实验或 ablation。
            不建议作为真实 test 推理方式，因为会泄漏 GT CT。

        source_init=False:
            默认从可学习 noise 开始。

        source_init=True:
            把 source MRI 编到 latent 后加噪，类似 TiNO-Edit img2img。
            但如果你的 VAE 主要学习 target CT，这个选项未必稳定。
        """
        was_training = self.training
        # old_requires_grad = [p.requires_grad for p in self.parameters()]

        self.eval()

        # # TiNO 推理阶段不更新模型权重，只更新 noise 和 timesteps。
        # for p in self.parameters():
        #     p.requires_grad_(False)

        try:
            z_gt, cond = self.get_input(batch, self.first_stage_key)
            shape = z_gt.shape

            sampler = TiNODDIMSampler2D(self)

            init_latent = None

            if source_init:
                src = rearrange(batch["source_cond"], "b h w c -> b c h w")
                src = src.to(self.device).float()

                # 注意：如果你的 first-stage autoencoder 主要训练 CT，
                # encode MRI 可能不稳定，所以默认 source_init=False。
                src_posterior = self.encode_first_stage(src)
                init_latent = self.get_first_stage_encoding(src_posterior).detach()

            if use_target_loss:
                # paired setting / validation upper bound
                def loss_fn(z_pred, pred_x0):
                    loss = 0.0

                    # latent L1：不用 decode，显存更省。
                    loss = loss + F.l1_loss(z_pred, z_gt.detach())

                    if lambda_pixel > 0:
                        pred_img = self.decode_first_stage_grad(z_pred)
                        gt_img = batch[self.first_stage_key]
                        gt_img = rearrange(gt_img, "b h w c -> b c h w")
                        gt_img = gt_img.to(self.device).float()
                        loss = loss + lambda_pixel * F.l1_loss(pred_img, gt_img)

                    return loss

            else:
                # no-reference / test-time setting
                src = rearrange(batch["source_cond"], "b h w c -> b c h w")
                src = src.to(self.device).float()
                src_edge = sobel2d(src).detach()

                mask = None
                if "mask_cond" in batch:
                    mask = rearrange(batch["mask_cond"], "b h w c -> b c h w")
                    mask = mask.to(self.device).float()

                    # 你的 dataset 会按 cond_min / cond_max 归一化 mask。
                    # 如果 mask 在 [-1, 1]，转回 [0, 1]。
                    if mask.min() < 0:
                        mask = (mask + 1.0) / 2.0

                def loss_fn(z_pred, pred_x0):
                    pred_img = self.decode_first_stage_grad(z_pred)
                    pred_edge = sobel2d(pred_img)

                    edge_map = torch.abs(pred_edge - src_edge)

                    if mask is not None:
                        mask_resized = F.interpolate(
                            mask,
                            size=edge_map.shape[-2:],
                            mode="nearest",
                        )
                        weight = 1.0 + 2.0 * mask_resized
                        edge_loss = (weight * edge_map).mean()
                    else:
                        edge_loss = edge_map.mean()

                    loss = lambda_edge * edge_loss

                    return loss

            with torch.enable_grad():
                z_pred, opt_timesteps, opt_noise, last_loss = sampler.optimize(
                    cond=cond,
                    shape=shape,
                    loss_fn=loss_fn,
                    steps=ddim_steps,
                    opt_steps=opt_steps,
                    lr_noise=5e-3,
                    lr_t=1.0,
                    eta=0.0,
                    init_latent=init_latent,
                    lambda_noise=lambda_noise,
                )

            return z_pred, opt_timesteps, opt_noise, last_loss

        finally:
            # for p, req in zip(self.parameters(), old_requires_grad):
            #     p.requires_grad_(req)
            
            self.zero_grad(set_to_none=True)

            if was_training:
                self.train()


    def test_step(self, batch, batch_idx):
        _, cond_train, x_img, x_rec = super().get_input(
            batch,
            self.first_stage_key,
            return_first_stage_outputs=True
        )
        
        z_pred, opt_timesteps, opt_noise, last_loss = self.tino_sample_batch(
            batch=batch,
            ddim_steps=50,
            opt_steps=5,
            use_target_loss=False,
            source_init=False,
            lambda_edge=1.0,
            lambda_pixel=0.0,
            lambda_noise=1e-4,
        )

        with torch.no_grad():
            pred = self.decode_first_stage(z_pred)
            pred = torch.clamp(pred, -1.0, 1.0)
    
        print("x_img:", x_img.min().item(), x_img.max().item())
        print("x_rec:", x_rec.min().item(), x_rec.max().item())
        print("tino:", pred.min().item(), pred.max().item())
        print("last_loss_tino:", last_loss.item() if torch.is_tensor(last_loss) else last_loss)

        # 4) 从 batch 里拿原始文件名
        paths = batch["target_path"]  # list[str], 长度 B

        B = pred.shape[0]

        for i in range(B):
            base_name = os.path.splitext(os.path.basename(paths[i]))[0]

            x_i = x_img[i:i+1]      # 原始 target 图像
            xr_i = x_rec[i:i+1]     # AE 重建
            pred_i = pred[i:i+1]    # TiNO 生成结果

            # 5) 保存三种图像
            self.img_saver(
                x_i,
                "origin_x",
                i_type=".png",
                base_name=base_name
            )

            self.img_saver(
                xr_i,
                "ae_rec",
                i_type=".png",
                base_name=base_name
            )

            # 如果你的后续评估脚本原来读取后缀 "rec"，这里就继续用 "rec"
            self.img_saver(
                pred_i,
                "rec",
                i_type=".png",
                base_name=base_name
            )

            # 如果你想和普通 DDIM 结果区分，也可以改成：
            # self.img_saver(pred_i, "tino_rec", i_type=".png", base_name=base_name)

        return {
            "loss_tino": last_loss,
            "opt_timesteps": opt_timesteps,
        }    
        