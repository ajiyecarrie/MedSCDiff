import hydra
import numpy as np
import os

from pathlib import Path 
from torch.utils.data import DataLoader, Dataset

from monai.utils import set_determinism
from monai.transforms import (
    AsDiscrete,
    LoadImage,
    EnsureChannelFirstd,
    Compose,
    CropForegroundd,
    LoadImaged,
    Orientationd,
    RandCropByPosNegLabeld,
    ScaleIntensityRanged,
    ScaleIntensityd,
    NormalizeIntensityd,
    Spacingd,
    EnsureType,
    Resized,
    SaveImage,
)
import monai.transforms as mt

from monai.networks.layers import Norm
from monai.data import CacheDataset, list_data_collate, decollate_batch, Dataset
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), os.path.pardir)))
from ldm.transfer_paired import generate_fake_t1


def prepare_dataset(data_path, resize_size, img_resize_size=None, cond_path=None, split="train",cond_nums=[1,2]):
    
    if split == "train":
        data_path = Path(data_path) / "train/image_T2"
    else:
        data_path = Path(data_path) / "test/image_T2"

    # if "data_path" in config.keys():
    data_list = sorted(Path(data_path).glob("*.png"))
    print(f"加载训练数据的根目录：{data_path}")
    print(len(data_list))
    if cond_path:
        if split == "train":
            # cond_path = Path(cond_path) / "train/image_T2"
            # cond_path = sorted(Path(cond_path).glob("*.png"))
            # cond_png = cond_path
            # cond_png = generate_fake_t1(t2_paths=cond_png, cyclegan_ckpt="/disk/cx/Unpaired-Medical-SynDiff/logs/cyclegan/pl_train_cyclegan-2025-11-05/07-49-33/latest.ckpt")
            # cond_list = cond_png
            cond_path = Path(cond_path) / "train/image_T2_fake"
            cond_list = sorted(Path(cond_path).glob("*.png"))
            cond_png = cond_list
            print(len(cond_list))
        else:
            cond_path = Path(cond_path) / "test/image_T1"
            cond_list = sorted(Path(cond_path).glob("*.png"))
            cond_png = cond_list
        # print(f"加载训练数据的根目录：{cond_path}")
        print(len(cond_list))

    # * create data_dicts, a list of dictionary with keys "image" and "cond",  cond means x-ray 2d png image
    data_dicts = []
    if cond_path:
        for image, cond in zip(data_list, cond_list):
            tmp = {"image": image}
            if 1 in cond_nums:
                tmp["cond1"] = cond
            if 2 in cond_nums:
                tmp["cond2"] = cond_png[1]
            if 3 in cond_nums:
                tmp["cond3"] = cond_png[2]
            data_dicts.append(tmp)
    else:
        for image in data_list:
            tmp = {"image": image}
            data_dicts.append(tmp)
    cond_keys = []
    load_keys = ["image"]
    if 1 in cond_nums:
        cond_keys.append("cond1")
        load_keys.append("cond1")
    if 2 in cond_nums:
        cond_keys.append("cond2")
        load_keys.append("cond2")
    if 3 in cond_nums:
        cond_keys.append("cond3")
        load_keys.append("cond3")
    # print(cond_keys)
    # load_keys.append("image")
    # print(load_keys)

    # 仅限于小试，正式训练需要给注释掉
    if split == "train":
        data_dicts = data_dicts[: int(len(data_dicts) * 0.2)]
    else:
        data_dicts = data_dicts[int(len(data_dicts) * 0.8) :]
    
    set_determinism(seed=0)

    if cond_path:
        if split == "train":
            train_transforms = Compose([
                # LoadImaged(keys=["image"], ensure_channel_first=True),
                LoadImaged(keys=load_keys, ensure_channel_first=True),
                Resized(keys=["image"], spatial_size=resize_size),
                Resized(keys=cond_keys, spatial_size=img_resize_size),
                ScaleIntensityd(keys=["image"], minv=-1, maxv=1),
                ScaleIntensityd(keys=cond_keys, minv=-1, maxv=1),
            ])
        else:
            train_transforms = Compose([
                LoadImaged(keys=load_keys, ensure_channel_first=True),
                Resized(keys=["image"], spatial_size=resize_size),
                Resized(keys=cond_keys, spatial_size=img_resize_size),
                ScaleIntensityd(keys=["image"], minv=-1, maxv=1),
                ScaleIntensityd(keys=cond_keys, minv=-1, maxv=1),
            ])
    else:
        train_transforms = Compose(
            [
                LoadImaged(keys=["image"], ensure_channel_first=True),
                Resized(keys=["image"], spatial_size=resize_size),
                ScaleIntensityd(keys=["image"], minv=-1, maxv=1),
            ]
        )
    if split == "train":
        train_ds = CacheDataset(data=data_dicts, transform=train_transforms, cache_rate=1.0, num_workers=0)
    else:
        train_ds = Dataset(data=data_dicts, transform=train_transforms)
    shuffle = False if split == "test" else True

    # train_ds = Dataset(data=data_dicts, transform=train_transforms)
    # shuffle = False

    train_dl = DataLoader(train_ds, batch_size=1, num_workers=4, shuffle=shuffle)
    return train_dl


@hydra.main(config_path="../conf", config_name="config/ldm.yaml", version_base="1.3")
def main(config):
    config = config["config"]
    # train_dl = prepare_dataset(
    #     data_path=config.data_path, resize_size=config.resize_size, cond_path=config.cond_path, split="test"
    # )
    test_dl = prepare_dataset(
        cond_path=config.cond_path,
        data_path=config.data_path,
        resize_size=config.resize_size,
        img_resize_size=config.img_resize_size,
        split="train",
    )

    for i in test_dl:
        # print(i["image"])
        # continue
        # print(i["cond1"].shape)
        # cond1 = i["cond1"]
        # cond1 = i["cond1"].permute(0, 2, 3, 1)
        # cond1 = cond1 * 255
        # cond = cond[:, :, :, :3]
        # print(f"max value {max(cond)}, min value {min(cond)}")
        # cond = cond * 255
        # print(cond.shape)
        img = i["image"]
        # img = img.squeeze(0)
        # img = img * 255
        img = (img + 1) * 127.5
        print(img.shape)
        # print(img.affine)
        saver_origin = SaveImage(
            output_dir="./",
            output_ext=".nii.gz",
            output_postfix="cache",
            separate_folder=False,
            output_dtype=np.uint8,
            # scale=255,
            resample=False,
            squeeze_end_dims=True,
            writer="NibabelWriter",
        )
        saver_origin(img)

        # saver = SaveImage(
        #     output_dir="./",
        #     output_ext=".png",
        #     output_postfix="PIL",
        #     output_dtype=np.uint8,
        #     resample=False,
        #     squeeze_end_dims=True,
        #     writer="PILWriter",
        # )
        # img = saver(cond1)
        break
        # break


def test_save_image():
    # img = LoadImage()
    path = "/disk/ssy/data/drr/feijiejie/all/LNDb-0210.nii"
    trans = Compose(
        [
            LoadImaged(keys="image", ensure_channel_first=True),
            # Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear")),
            Resized(keys="image", spatial_size=(128, 128, 128)),
            # ScaleIntensityd(keys="image"),
            ScaleIntensityRanged(keys="image", a_min=-1000, a_max=400, b_min=-1, b_max=1, clip=True),
        ]
    )
    d = {"image": path}
    img = trans(d)
    img = img["image"]
    # print(img.shape)
    # print(img.affine)
    # print(img.meta.keys())
    img = (img + 1) * 127.5
    # print(img.shape)
    saver_origin = SaveImage(
        output_dir="./",
        output_ext=".nii.gz",
        output_postfix="origin",
        separate_folder=False,
        output_dtype=np.uint8,
        # scale=255,
        resample=False,
        squeeze_end_dims=True,
        writer="NibabelWriter",
    )
    saver_origin(img)


if __name__ == "__main__":
    main()
    # test_save_image()
