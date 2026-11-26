"""Оцінка моделі на чистому CIFAR-10 і на CIFAR-10-C (15 спотворень x 5 рівнів).

Приклади запуску (з кореня репозиторію):
    # швидка перевірка: по 500 картинок, 2 спотворення
    python src/eval.py --model clip_vit_b32 --limit 500 --corruptions gaussian_noise fog
    # повний прогін донавченої моделі (будь-який чекпоінт з finetune.py)
    python src/eval.py --model resnet50 --checkpoint checkpoints/resnet50_clean.pt

Результати:
    results/<run>_detailed.csv - колонки: model, pretrain, augmix, seed, corruption, severity,
                                 accuracy, error, n_images (рядок severity=0 - чистий тест)
    results/<run>_summary.csv  - підсумок: чиста точність, середня по спотвореннях, падіння
"""

import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from cifar10c_data import CORRUPTIONS, SEVERITIES, load
from model_zoo import MODELS, build_model
from utils import get_device, set_seed

# Корінь репозиторію = папка над src/. Від нього рахуємо шляхи за замовчуванням.
REPO_ROOT = Path(__file__).resolve().parent.parent

# Звідки взяті початкові ваги кожної моделі (колонка pretrain у CSV).
PRETRAIN = {"resnet50": "imagenet", "vit_s": "imagenet", "clip_vit_b32": "openai"}


def parse_args():
    p = argparse.ArgumentParser(description="Оцінка стійкості моделі на CIFAR-10-C")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--checkpoint", default=None, type=Path,
                   help="ваги після донавчання (для resnet50/vit_s)")
    p.add_argument("--run-name", default=None,
                   help="назва для файлів результатів (за замовч. = назва чекпоінта або model)")
    p.add_argument("--cifar10c-dir", default=REPO_ROOT / "data" / "CIFAR-10-C", type=Path)
    p.add_argument("--cifar10-dir", default=REPO_ROOT / "data", type=Path)
    p.add_argument("--out-dir", default=REPO_ROOT / "results", type=Path)
    p.add_argument("--corruptions", nargs="+", default=CORRUPTIONS)
    p.add_argument("--severities", nargs="+", type=int, default=SEVERITIES)
    p.add_argument("--limit", type=int, default=None, help="лише перші N картинок (для перевірки)")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42,
                   help="seed оцінки; якщо є чекпоінт, у CSV пишемо seed навчання з чекпоінта")
    return p.parse_args()


def checkpoint_info(path):
    """Читає з чекпоінта, з якими налаштуваннями модель навчалась (augmix, seed)."""
    saved = torch.load(path, map_location="cpu", weights_only=True).get("args", {})
    return {"augmix": saved.get("augmix") == "True", "seed": int(saved.get("seed", -1))}


@torch.no_grad()  # під час оцінки градієнти не потрібні -> менше пам'яті й швидше
def accuracy(model, preprocess, images, labels, device, batch_size=256):
    """Частка правильно вгаданих картинок (від 0 до 1).

    images - тензор uint8 N x 3 x 32 x 32, labels - тензор N (як повертає load()).
    """
    model.eval()  # вимикає dropout і т.п. режими навчання
    correct = 0
    for i in range(0, len(labels), batch_size):  # ідемо пачками по batch_size картинок
        x = images[i:i + batch_size].to(device, non_blocking=True)
        y = labels[i:i + batch_size].to(device, non_blocking=True)
        x = preprocess(x)  # 32 -> 224 bicubic, нормалізація з конфігу моделі
        # autocast - рахуємо у float16: удвічі менше пам'яті, швидше на RTX, точність майже та сама.
        with torch.autocast(device_type=device.type, dtype=torch.float16,
                            enabled=device.type == "cuda"):
            logits = model(x)
        pred = logits.argmax(dim=1)          # номер класу з найбільшим числом
        correct += (pred == y).sum().item()  # скільки вгадали в цій пачці
    return correct / len(labels)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()

    if args.checkpoint is not None:
        info = checkpoint_info(args.checkpoint)
        run_name = args.run_name or args.checkpoint.stem
    else:
        info = {"augmix": False, "seed": args.seed}
        run_name = args.run_name or args.model
    meta = {"model": args.model, "pretrain": PRETRAIN[args.model], **info}

    model, preprocess = build_model(args.model, checkpoint=args.checkpoint)
    model = model.to(device).eval()

    # Список вимірів: спочатку чистий тест (severity 0), далі кожне спотворення на кожному рівні.
    jobs = [("clean", 0)] + [(c, s) for c in args.corruptions for s in args.severities]
    rows = []
    start_time = time.time()
    for corruption, severity in jobs:
        images, labels = load(corruption, severity, args.cifar10c_dir, args.cifar10_dir, args.limit)
        acc = accuracy(model, preprocess, images, labels, device, args.batch_size)
        rows.append({**meta, "corruption": corruption, "severity": severity,
                     "accuracy": acc, "error": 1 - acc, "n_images": len(labels)})
        print(f"{corruption:>18s}  рівень {severity}: {acc:.4f}")
    print(f"Час: {time.time() - start_time:.0f} с")

    # Зберігаємо детальну таблицю.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    detailed = pd.DataFrame(rows)
    detailed.insert(0, "run", run_name)
    detailed_path = args.out_dir / f"{run_name}_detailed.csv"
    detailed.to_csv(detailed_path, index=False)

    # Підсумок по моделі.
    clean_acc = rows[0]["accuracy"]
    corrupted = detailed[detailed["severity"] > 0]
    mean_c_acc = corrupted["accuracy"].mean()
    summary = pd.DataFrame([{
        "run": run_name, **meta,
        "clean_accuracy": clean_acc,
        "mean_corrupted_accuracy": mean_c_acc,
        # Середня похибка на спотвореннях без нормування (unnormalized mCE).
        # Нормоване mCE (відносно базової моделі) рахує compute_mce.py.
        "mean_corruption_error": 1 - mean_c_acc,
        "accuracy_drop": clean_acc - mean_c_acc,                         # у частках (×100 = п.п.)
        "relative_accuracy_drop": (clean_acc - mean_c_acc) / clean_acc,  # відносне падіння
        "n_corruptions": corrupted["corruption"].nunique(),
        "limit": args.limit,
    }])
    summary_path = args.out_dir / f"{run_name}_summary.csv"
    summary.to_csv(summary_path, index=False)

    print(summary.T.to_string(header=False))
    print(f"Збережено: {detailed_path}\n           {summary_path}")


if __name__ == "__main__":
    main()
