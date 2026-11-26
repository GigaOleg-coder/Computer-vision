"""Моделі для експериментів: ResNet-50, ViT-S і CLIP zero-shot.

Щоб додати нову модель, достатньо написати функцію build_<щось>() і додати її в MODELS.
Кожна функція повертає пару (model, preprocess):
    model      - нейромережа, яка з картинок повертає 10 чисел (logits) на кожну картинку
    preprocess - функція, яка готує пачку картинок uint8 32x32 до входу цієї моделі
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from cifar10c_data import CIFAR10_CLASSES


class GpuPreprocess:
    """Підготовка пачки картинок прямо на відеокарті (так набагато швидше, ніж по одній).

    1) uint8 0..255 -> float 0..1
    2) збільшення 32x32 -> size x size (моделі навчені на ImageNet бачили картинки 224x224)
    3) нормалізація: (x - mean) / std з тими mean/std, з якими модель навчалась
    """

    def __init__(self, size, mean, std, interpolation="bicubic"):
        self.size = size
        self.interpolation = interpolation
        # view(1, 3, 1, 1) - щоб числа застосовувались до кожного з 3 каналів (R, G, B).
        self.mean = torch.tensor(mean).view(1, 3, 1, 1)
        self.std = torch.tensor(std).view(1, 3, 1, 1)

    def __call__(self, images_uint8):
        x = images_uint8.float() / 255.0
        x = F.interpolate(x, size=(self.size, self.size),
                          mode=self.interpolation, align_corners=False)
        mean = self.mean.to(x.device)
        std = self.std.to(x.device)
        return (x - mean) / std


def _build_timm(timm_name, checkpoint, pretrained, for_training=False):
    """Спільний код для моделей з бібліотеки timm (ResNet-50, ViT-S)."""
    import timm

    # num_classes=10 - замінюємо останній шар (голову) з 1000 класів ImageNet на 10 класів CIFAR-10.
    # pretrained=True - завантажуємо ваги, навчені на ImageNet (вони вміють «бачити»).
    model = timm.create_model(timm_name, pretrained=pretrained, num_classes=10)

    if checkpoint is not None:
        # Ваги після донавчання на CIFAR-10 (файл з finetune.py).
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
    elif not for_training:
        print(f"[!] {timm_name}: чекпоінт не задано - голова на 10 класів випадкова. "
              "Точність буде ~10%, це годиться лише для перевірки, що скрипт працює.")

    # Беремо з timm розмір входу, mean/std і спосіб масштабування саме для цієї моделі.
    cfg = timm.data.resolve_data_config({}, model=model)
    preprocess = GpuPreprocess(cfg["input_size"][-1], cfg["mean"], cfg["std"],
                               cfg.get("interpolation", "bicubic"))
    return model, preprocess


def build_resnet50(checkpoint=None, pretrained=True, for_training=False):
    return _build_timm("resnet50", checkpoint, pretrained, for_training)


def build_vit_s(checkpoint=None, pretrained=True, for_training=False):
    return _build_timm("vit_small_patch16_224", checkpoint, pretrained, for_training)


class ClipZeroShot(nn.Module):
    """CLIP без навчання: порівнюємо картинку з текстовими описами класів.

    Для кожного класу робимо текст "a photo of a {клас}." і отримуємо його вектор.
    Картинка теж перетворюється у вектор. Клас, текст якого найбільше схожий
    на картинку (косинусна схожість), і є відповіддю моделі.
    """

    def __init__(self, clip_model, tokenizer, classes, template="a photo of a {}."):
        super().__init__()
        self.clip = clip_model
        texts = [template.format(c) for c in classes]
        with torch.no_grad():
            text_features = self.clip.encode_text(tokenizer(texts))
            # Ділимо на довжину вектора -> далі скалярний добуток = косинусна схожість.
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        # register_buffer - щоб вектори класів переїжджали на GPU разом з моделлю.
        self.register_buffer("text_features", text_features)

    def forward(self, images):
        image_features = self.clip.encode_image(images)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        # 100 - «температура» з CLIP; на точність (argmax) не впливає.
        return 100.0 * image_features @ self.text_features.T


def build_clip(checkpoint=None, pretrained=True, arch="ViT-B-32", tag="openai"):
    import open_clip

    if checkpoint is not None:
        raise ValueError("CLIP zero-shot не використовує чекпоінт.")
    clip_model, _, _ = open_clip.create_model_and_transforms(arch, pretrained=tag)
    tokenizer = open_clip.get_tokenizer(arch)
    model = ClipZeroShot(clip_model, tokenizer, CIFAR10_CLASSES)
    # Стандартна підготовка CLIP: 224x224, bicubic, mean/std з навчання OpenAI.
    preprocess = GpuPreprocess(224, open_clip.OPENAI_DATASET_MEAN,
                               open_clip.OPENAI_DATASET_STD, "bicubic")
    return model, preprocess


# Реєстр моделей: назва в командному рядку -> функція, що будує модель.
MODELS = {
    "resnet50": build_resnet50,
    "vit_s": build_vit_s,
    "clip_vit_b32": build_clip,
}


def build_model(name, checkpoint=None, pretrained=True):
    if name not in MODELS:
        raise ValueError(f"Невідома модель '{name}'. Доступні: {list(MODELS)}")
    return MODELS[name](checkpoint=checkpoint, pretrained=pretrained)
