"""Донавчання ImageNet-моделі (ResNet-50 або ViT-S) на чистому CIFAR-10.

Навіщо: моделі з timm навчені на ImageNet (1000 класів). Ми замінюємо останній шар на 10 класів
і кілька епох донавчаємо всю мережу на 50000 чистих картинках CIFAR-10.
Спотворені картинки (CIFAR-10-C) модель під час навчання НЕ бачить - тільки під час оцінки.

Приклади:
    python src/finetune.py --model resnet50 --epochs 5
    python src/finetune.py --model resnet50 --epochs 5 --augmix --run-name resnet50_augmix
    # швидка перевірка, що все працює:
    python src/finetune.py --model resnet50 --epochs 1 --limit 2000

Результат: checkpoints/<run>.pt (ваги) і results/<run>_train_log.csv (історія навчання).
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.transforms import v2 as T

from cifar10c_data import NumpyImageDataset, load, load_clean
from eval import accuracy
from model_zoo import MODELS
from utils import get_device, set_seed

REPO_ROOT = Path(__file__).resolve().parent.parent

# Налаштування за замовчуванням для кожної моделі: (оптимізатор, швидкість навчання lr).
# CNN добре донавчається SGD, трансформерам зазвичай краще AdamW з меншим lr.
DEFAULTS = {"resnet50": ("sgd", 0.01), "vit_s": ("adamw", 1e-4)}


def parse_args():
    # Спочатку читаємо лише --config: файл з configs/ задає значення за замовчуванням,
    # а аргументи з командного рядка (якщо вказані) їх перекривають.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    known, _ = pre.parse_known_args()

    p = argparse.ArgumentParser(description="Донавчання моделі на чистому CIFAR-10", parents=[pre])
    p.add_argument("--model", choices=list(DEFAULTS))
    p.add_argument("--run-name", default=None, help="за замовч. <model>_clean")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--augmix", action="store_true", help="додати аугментацію AugMix (для Насті)")
    p.add_argument("--limit", type=int, default=None, help="лише перші N навчальних картинок")
    p.add_argument("--workers", type=int, default=2, help="процеси для підготовки даних")
    p.add_argument("--cifar10-dir", default=REPO_ROOT / "data", type=Path)
    p.add_argument("--seed", type=int, default=42)
    if known.config is not None:
        import yaml
        with open(known.config, encoding="utf-8") as f:
            p.set_defaults(**yaml.safe_load(f))  # ключі yaml = назви аргументів (з _ замість -)
    args = p.parse_args()
    if args.model is None:
        p.error("потрібно вказати --model або --config")
    return args


def build_train_transform(use_augmix):
    """Аугментації на маленьких картинках 32x32 (до збільшення до 224).

    RandomCrop з padding=4 - трохи зсуваємо картинку; RandomHorizontalFlip - віддзеркалюємо.
    Це стандарт для CIFAR-10: модель бачить різні варіанти й менше перенавчається.
    """
    ops = [T.RandomCrop(32, padding=4), T.RandomHorizontalFlip()]
    if use_augmix:
        # AugMix з torchvision: змішує кілька випадкових спотворень картинки.
        # (В оригінальній статті є ще JSD-loss - це вже частина роботи Насті.)
        ops.append(T.AugMix())
    return T.Compose(ops)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    run_name = args.run_name or f"{args.model}_clean"
    opt_name, default_lr = DEFAULTS[args.model]
    lr = args.lr or default_lr

    model, preprocess = MODELS[args.model](for_training=True)  # без чекпоінта: ваги ImageNet
    model = model.to(device)

    train_x, train_y = load_clean(args.cifar10_dir, train=True, limit=args.limit)
    test_x, test_y = load("clean", 0, cifar10_dir=args.cifar10_dir)  # чистий тест як тензори
    train_loader = DataLoader(
        NumpyImageDataset(train_x, train_y, build_train_transform(args.augmix)),
        batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
        pin_memory=True, drop_last=True, persistent_workers=args.workers > 0)

    if opt_name == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    # Косинусний розклад: lr плавно зменшується від lr до 0 до кінця навчання.
    total_steps = args.epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    # GradScaler - потрібен для навчання у float16, щоб маленькі градієнти не «зникали».
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()  # режим навчання (вмикає dropout, оновлення BatchNorm)
        t0, running_loss = time.time(), 0.0
        for step, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=device.type == "cuda"):
                loss = loss_fn(model(preprocess(x)), y)  # наскільки модель помиляється
            optimizer.zero_grad(set_to_none=True)  # обнуляємо старі градієнти
            scaler.scale(loss).backward()           # рахуємо градієнти (зворотне поширення)
            scaler.step(optimizer)                  # крок оптимізатора: оновлюємо ваги
            scaler.update()
            scheduler.step()
            running_loss += loss.item()
            if step % 100 == 0:
                print(f"епоха {epoch} крок {step}/{len(train_loader)} loss {running_loss / step:.4f}")

        model.eval()
        test_acc = accuracy(model, preprocess, test_x, test_y, device, batch_size=256)
        history.append({"epoch": epoch, "train_loss": running_loss / len(train_loader),
                        "clean_test_accuracy": test_acc, "seconds": time.time() - t0})
        print(f"== епоха {epoch}: точність на чистому тесті {test_acc:.4f} "
              f"({time.time() - t0:.0f} с)")

    ckpt_dir = REPO_ROOT / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt_path = ckpt_dir / f"{run_name}.pt"
    torch.save({"model": model.state_dict(), "args": {k: str(v) for k, v in vars(args).items()},
                "clean_test_accuracy": test_acc}, ckpt_path)
    (REPO_ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(REPO_ROOT / "results" / f"{run_name}_train_log.csv", index=False)
    print(f"Збережено ваги: {ckpt_path}")


if __name__ == "__main__":
    main()
