"""DB1404 数据集加载模块 - 支持在线数据增强"""

import random
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageFilter
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms


# ============================================================
# 自定义增强操作
# ============================================================

class GaussianBlurTransform:
    """高斯模糊"""
    def __init__(self, radius: float = 1.0) -> None:
        self.radius = radius

    def __call__(self, img: Image.Image) -> Image.Image:
        return img.filter(ImageFilter.GaussianBlur(self.radius))


class AddBlackNoise:
    """添加黑色噪点"""
    def __init__(self, noise_density: float = 0.02) -> None:
        self.noise_density = noise_density

    def __call__(self, img: Image.Image) -> Image.Image:
        img_array = np.array(img).astype(np.uint8)
        h, w = img_array.shape[:2]
        num_noise = int(h * w * self.noise_density)
        noise_indices = np.random.choice(h * w, replace=False, size=num_noise)
        for idx in noise_indices:
            y = idx // w
            x = idx % w
            img_array[y, x] = 0
        return Image.fromarray(img_array)


class RandomGridDistortion:
    """随机网格畸变"""
    def __init__(self, grid_width: int = 6, grid_height: int = 6, magnitude: int = 3) -> None:
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.magnitude = magnitude

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        # 创建网格控制点
        x_step = w / self.grid_width
        y_step = h / self.grid_height

        # 原始网格点
        src_points = []
        for j in range(self.grid_height + 1):
            for i in range(self.grid_width + 1):
                src_points.append((i * x_step, j * y_step))

        # 扰动后的网格点
        dst_points = []
        for j in range(self.grid_height + 1):
            for i in range(self.grid_width + 1):
                dx = random.uniform(-self.magnitude, self.magnitude)
                dy = random.uniform(-self.magnitude, self.magnitude)
                # 边界点不移动
                if i == 0 or i == self.grid_width or j == 0 or j == self.grid_height:
                    dst_points.append((i * x_step, j * y_step))
                else:
                    dst_points.append((i * x_step + dx, j * y_step + dy))

        # 使用 PIL 的 transform 进行网格变形
        coeffs = self._find_coeffs(dst_points, src_points)
        return img.transform((w, h), Image.Transform.PERSPECTIVE,
                             coeffs, Image.Resampling.BICUBIC)

    def _find_coeffs(self, pa: list, pb: list) -> list:
        matrix = []
        for p1, p2 in zip(pa, pb):
            matrix.append([p1[0], p1[1], 1, 0, 0, 0, -p2[0] * p1[0], -p2[0] * p1[1]])
            matrix.append([0, 0, 0, p1[0], p1[1], 1, -p2[1] * p1[0], -p2[1] * p1[1]])

        A = np.matrix(matrix, dtype=float)
        B = np.array(pb).reshape(8)

        res = np.dot(np.linalg.inv(A.T * A) * A.T, B)
        return np.array(res).reshape(8).tolist()


class RandomZoom:
    """随机缩放（放大后裁剪回原尺寸）"""
    def __init__(self, min_factor: float = 1.0, max_factor: float = 1.5) -> None:
        self.min_factor = min_factor
        self.max_factor = max_factor

    def __call__(self, img: Image.Image) -> Image.Image:
        factor = random.uniform(self.min_factor, self.max_factor)
        w, h = img.size
        new_w = int(w * factor)
        new_h = int(h * factor)
        img = img.resize((new_w, new_h), Image.Resampling.BICUBIC)
        # 居中裁剪回原尺寸
        left = (new_w - w) // 2
        top = (new_h - h) // 2
        return img.crop((left, top, left + w, top + h))


# ============================================================
# 数据集类
# ============================================================

class DB1404Dataset(Dataset):
    """DB1404 手写汉字分类数据集

    目录结构:
        DB1404/
            0001/
                0001+1.jpg, 0001+2.jpg, ...
            0002/
                0002+1.jpg, 0002+2.jpg, ...
            ...
    """

    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
    ) -> None:
        self.root = Path(root)
        self.transform = transform

        # 收集所有类别目录和样本
        self.samples: list[tuple[str, int]] = []  # (image_path, label)
        self.classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}

        class_dirs = sorted(
            [d for d in self.root.iterdir() if d.is_dir()],
            key=lambda x: x.name,
        )

        for idx, class_dir in enumerate(class_dirs):
            class_name = class_dir.name
            self.classes.append(class_name)
            self.class_to_idx[class_name] = idx

            for img_path in sorted(class_dir.glob("*.jpg")):
                self.samples.append((str(img_path), idx))

        print(f"[DB1404Dataset] 加载完成: {len(self.classes)} 类, {len(self.samples)} 张图片")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple:
        img_path, label = self.samples[index]
        image = Image.open(img_path).convert("L")  # 灰度图单通道

        if self.transform:
            image = self.transform(image)

        return image, label


# ============================================================
# 数据增强配置
# ============================================================

def get_transforms(
    img_size: int = 64,
    augment: bool = True,
    clean_ratio: float = 0.2,  # 保留原始干净图像的比例
) -> tuple:
    """获取训练/验证数据增强

    Args:
        img_size: 输入图片尺寸
        augment: 是否启用增强
        clean_ratio: 保留干净图像的比例 (0~1)
    """
    # 基础变换（所有图像都经过）
    base_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    if not augment:
        return base_transform, base_transform

    # 训练集增强变换
    # 策略：以 clean_ratio 概率返回干净图像，否则应用随机增强
    augment_list = [
        # 几何变换
        transforms.RandomRotation(degrees=15),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomApply([
            RandomZoom(min_factor=1.0, max_factor=1.3),
        ], p=0.5),
        transforms.RandomApply([
            RandomGridDistortion(grid_width=6, grid_height=6, magnitude=3),
        ], p=0.3),
        transforms.RandomApply([
            transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
        ], p=0.3),

        # 像素变换
        transforms.RandomApply([
            transforms.ColorJitter(brightness=(0.5, 1.0)),
        ], p=0.5),
        transforms.RandomApply([
            GaussianBlurTransform(radius=1.0),
        ], p=0.3),
        transforms.RandomApply([
            AddBlackNoise(noise_density=0.02),
        ], p=0.5),
    ]

    # 自定义增强包装器：以 clean_ratio 概率跳过增强
    class AugmentWithCleanRatio:
        def __init__(self, clean_ratio: float, augment_transforms: list, base: Callable) -> None:
            self.clean_ratio = clean_ratio
            self.augment = transforms.Compose(augment_transforms)
            self.base = base

        def __call__(self, img: Image.Image):
            if random.random() < self.clean_ratio:
                # 返回干净图像（只做 resize 和 normalize）
                return self.base(img)
            else:
                # 应用增强
                img = self.augment(img)
                return self.base(img)

    train_transform = AugmentWithCleanRatio(
        clean_ratio=clean_ratio,
        augment_transforms=augment_list,
        base=base_transform,
    )

    # 验证集不做增强
    val_transform = base_transform

    return train_transform, val_transform


def get_dataloaders(
    root: str,
    batch_size: int = 128,
    num_workers: int = 4,
    val_ratio: float = 0.2,
    img_size: int = 64,
    augment: bool = True,
    clean_ratio: float = 0.2,
) -> tuple[DataLoader, DataLoader, int]:
    """获取训练/验证 DataLoader

    Args:
        root: 数据集根目录
        batch_size: 批次大小
        num_workers: 数据加载线程数
        val_ratio: 验证集比例
        img_size: 输入图片尺寸
        augment: 是否启用数据增强
        clean_ratio: 保留干净图像的比例

    Returns:
        train_loader, val_loader, num_classes
    """
    train_transform, val_transform = get_transforms(
        img_size=img_size,
        augment=augment,
        clean_ratio=clean_ratio,
    )

    # 先创建完整数据集（无 transform）
    full_dataset = DB1404Dataset(root=root)
    num_classes = len(full_dataset.classes)

    # 划分训练集/验证集
    total = len(full_dataset)
    val_size = int(total * val_ratio)
    train_size = total - val_size

    train_dataset, val_dataset = random_split(
        full_dataset,
        [train_size, val_size],
        generator=None,
    )

    # 分别设置 transform
    train_dataset.dataset.transform = train_transform
    val_dataset.dataset.transform = val_transform

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader, num_classes
