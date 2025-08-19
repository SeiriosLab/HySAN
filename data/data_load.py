import os
import torch
import numpy as np
from PIL import Image as Image
from data import PairCompose, PairRandomCrop, PairRandomHorizontalFilp, PairToTensor
from torchvision.transforms import functional as F
from torch.utils.data import Dataset, DataLoader
import tifffile

def train_dataloader(path, batch_size=64, num_workers=0, use_transform=True):
    image_dir = os.path.join(path, 'train')

    transform = None
    if use_transform:
        transform = PairCompose(
            [
                PairRandomCrop(256),
                PairRandomHorizontalFilp(),
                # PairToTensor()
            ]
        )
    dataloader = DataLoader(
        DeblurDataset(image_dir, transform=transform),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    return dataloader


def test_dataloader(path, batch_size=1, num_workers=0):
    image_dir = os.path.join(path, 'test')
    dataloader = DataLoader(
        DeblurDataset(image_dir, is_test=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return dataloader


def valid_dataloader(path, batch_size=1, num_workers=0):
    image_dir = os.path.join(path, 'valid')
    dataloader = DataLoader(
        DeblurDataset(image_dir, is_test=True),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory = True
    )

    return dataloader


class DeblurDataset(Dataset):
    def __init__(self, image_dir, transform=None, is_test=False):
        self.image_dir = image_dir
        self.image_list = os.listdir(os.path.join(image_dir, 'blur/'))
        self._check_image(self.image_list)
        self.image_list.sort()
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.image_list)


    def __getitem__(self, idx):
        # 加载图像
        image_path = os.path.join(self.image_dir, 'blur', self.image_list[idx])
        label_path = os.path.join(self.image_dir, 'sharp', self.image_list[idx])

# ---------------------------------------------------------------------------------------
        # 使用 tifffile 加载图像
        image = tifffile.imread(image_path)
        label = tifffile.imread(label_path)

        # 确保图像为 16 位
        if image.dtype != np.uint16 or label.dtype != np.uint16:
            raise ValueError("Input image is not 16-bit!")

        # 归一化到 [0, 1]
        image = torch.from_numpy(image).unsqueeze(0).float() / 65535.0
        label = torch.from_numpy(label).unsqueeze(0).float() / 65535.0

        # 检查输入和目标中是否有 NaN 或 Inf
        if torch.isnan(image).any() or torch.isinf(image).any():
            print(f"Invalid value found in input image: {image_path}")
            raise ValueError("Input tensor contains NaN or Inf!")
        if torch.isnan(label).any() or torch.isinf(label).any():
            print(f"Invalid value found in target image: {label_path}")
            raise ValueError("Target tensor contains NaN or Inf!")

        if self.transform:
            image, label = self.transform(image, label)
        
        if self.is_test:
            name = self.image_list[idx]
            return image, label, name
        return image, label
    # def _check_image(lst):
    #     for x in lst:
    #         splits = x.split('.')
    #         if splits[-1] not in ['png', 'jpg', 'jpeg']:
    #             raise ValueError


    def _check_image(self, lst):
        for x in lst:
            splits = x.split('.')
            if splits[-1].lower() not in ['png', 'jpg', 'jpeg', 'tif', 'tiff']:
                raise ValueError(f"Unsupported image format: {x}")
