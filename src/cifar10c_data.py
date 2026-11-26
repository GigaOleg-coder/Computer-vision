"""Завантаження даних: чистий CIFAR-10 і спотворений CIFAR-10-C.

Структура CIFAR-10-C (Hendrycks & Dietterich, 2019):
    CIFAR-10-C/
        gaussian_noise.npy   -> масив 50000 x 32 x 32 x 3 (uint8, пікселі 0..255)
        ...                  -> по одному файлу на кожне спотворення
        labels.npy           -> 50000 міток класів (0..9)
Кожен файл = 5 рівнів спотворення по 10000 картинок підряд:
    рядки 0..9999 -> рівень 1, 10000..19999 -> рівень 2, ..., 40000..49999 -> рівень 5.
Картинки - це тестова вибірка CIFAR-10 (10000 штук) у тому самому порядку.
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# 10 класів CIFAR-10 у правильному порядку (індекс = номер класу).
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]

# 15 основних спотворень з статті Hendrycks, згруповані за типом.
# (В архіві є ще 4 додаткові: speckle_noise, gaussian_blur, spatter, saturate -
#  у статті їх зазвичай не рахують у mCE, тому тут їх немає.)
CORRUPTIONS = [
    # шум
    "gaussian_noise", "shot_noise", "impulse_noise",
    # розмиття
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    # погода
    "snow", "frost", "fog", "brightness",
    # цифрові спотворення
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]

# 4 додаткові спотворення з архіву (для перевірки даних і можливих доп. експериментів).
EXTRA_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]

SEVERITIES = [1, 2, 3, 4, 5]
IMAGES_PER_SEVERITY = 10000


def load_corrupted(data_dir, corruption, severity, limit=None):
    """Повертає (картинки, мітки) для одного спотворення й одного рівня.

    data_dir   - папка, де лежить CIFAR-10-C (з файлами *.npy)
    corruption - назва спотворення, наприклад "gaussian_noise"
    severity   - рівень від 1 до 5
    limit      - якщо задано, беремо лише перші `limit` картинок (для швидкої перевірки)
    """
    data_dir = Path(data_dir)
    # mmap_mode="r" - не читаємо весь файл (150 МБ) у пам'ять, а лише потрібний шматок.
    images = np.load(data_dir / f"{corruption}.npy", mmap_mode="r")
    labels = np.load(data_dir / "labels.npy")

    # Рядки, що відповідають потрібному рівню.
    start = (severity - 1) * IMAGES_PER_SEVERITY
    end = start + IMAGES_PER_SEVERITY
    if limit is not None:
        end = start + min(limit, IMAGES_PER_SEVERITY)

    # np.array(...) копіює шматок у пам'ять, щоб далі з ним було зручно працювати.
    return np.array(images[start:end]), labels[start:end].astype(np.int64)


def load_clean(root, train=False, limit=None):
    """Повертає (картинки, мітки) чистого CIFAR-10 у тому ж форматі (N x 32 x 32 x 3, uint8).

    root  - папка, куди torchvision скачає CIFAR-10 (якщо його там ще немає)
    train - True: навчальна вибірка (50000), False: тестова (10000)
    """
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=root, train=train, download=True)
    images, labels = ds.data, np.array(ds.targets, dtype=np.int64)
    if limit is not None:
        images, labels = images[:limit], labels[:limit]
    return images, labels


def load(corruption, severity, cifar10c_dir="data/CIFAR-10-C", cifar10_dir="data", limit=None):
    """Єдина точка входу: повертає тензори (картинки, мітки) для оцінки.

    severity = 0      -> чистий тест CIFAR-10 (corruption ігнорується, можна "clean")
    severity = 1..5   -> CIFAR-10-C, спотворення corruption на цьому рівні
    Картинки: uint8, форма N x 3 x 32 x 32; мітки: int64, форма N. Без limit N = 10000.
    """
    if severity == 0:
        images, labels = load_clean(cifar10_dir, train=False, limit=limit)
    elif severity in SEVERITIES:
        if corruption not in CORRUPTIONS + EXTRA_CORRUPTIONS:
            raise ValueError(f"Невідоме спотворення '{corruption}'")
        images, labels = load_corrupted(cifar10c_dir, corruption, severity, limit)
    else:
        raise ValueError(f"severity має бути 0..5, отримано {severity}")
    # numpy N x H x W x C -> тензор PyTorch N x C x H x W
    return torch.from_numpy(np.ascontiguousarray(images)).permute(0, 3, 1, 2), torch.from_numpy(labels)


class NumpyImageDataset(Dataset):
    """Обгортка над масивом картинок для DataLoader з PyTorch.

    Повертає картинку як тензор uint8 у форматі C x H x W (3 x 32 x 32) і її мітку.
    transform - необов'язкові аугментації (наприклад, для донавчання або AugMix).
    Масштабування до 224 і нормалізація робляться потім на відеокарті (див. model_zoo.py).
    """

    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # H x W x C (як зберігає numpy) -> C x H x W (як очікує PyTorch).
        img = torch.from_numpy(np.ascontiguousarray(self.images[idx])).permute(2, 0, 1)
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])
