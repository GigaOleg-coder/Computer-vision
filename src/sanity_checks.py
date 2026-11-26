"""Перевірки здорового глузду (O5) для будь-якої моделі + перевірка даних (O2).

    0) дані: кожен .npy має форму 50000x32x32x3, labels.npy - 50000, є 15 + 4 спотворення
    1) перемішані мітки -> точність ~10% (модель не може «вгадати» випадкові відповіді)
    2) рівень 1 близький до чистого тесту, далі точність падає до рівня 5
    3) точність на чистому тесті збігається з тією, що записана під час навчання

Запуск (після eval.py для цієї моделі):
    python src/sanity_checks.py --model resnet50 --checkpoint checkpoints/resnet50_clean.pt
Результат: results/<run>_sanity.md (таблицю звідти копіюємо в README).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cifar10c_data import CORRUPTIONS, EXTRA_CORRUPTIONS, load
from eval import accuracy
from model_zoo import MODELS, build_model
from utils import get_device, set_seed

REPO_ROOT = Path(__file__).resolve().parent.parent


def check_data(cifar10c_dir):
    """Перевірка 0: форми всіх файлів CIFAR-10-C."""
    bad = []
    for name in CORRUPTIONS + EXTRA_CORRUPTIONS:
        path = cifar10c_dir / f"{name}.npy"
        if not path.exists():
            bad.append(f"{name}: файлу немає")
            continue
        arr = np.load(path, mmap_mode="r")
        if arr.shape != (50000, 32, 32, 3) or arr.dtype != np.uint8:
            bad.append(f"{name}: {arr.shape} {arr.dtype}")
    n_labels = len(np.load(cifar10c_dir / "labels.npy"))
    if n_labels != 50000:
        bad.append(f"labels.npy: {n_labels}")
    n = len(CORRUPTIONS + EXTRA_CORRUPTIONS)
    return not bad, f"{n} файлів (15 + 4), форма 50000×32×32×3 uint8, labels 50000" if not bad else "; ".join(bad)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--checkpoint", default=None, type=Path)
    p.add_argument("--run-name", default=None)
    p.add_argument("--cifar10c-dir", default=REPO_ROOT / "data" / "CIFAR-10-C", type=Path)
    p.add_argument("--cifar10-dir", default=REPO_ROOT / "data", type=Path)
    p.add_argument("--results-dir", default=REPO_ROOT / "results", type=Path)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)
    device = get_device()
    run_name = args.run_name or (args.checkpoint.stem if args.checkpoint else args.model)

    checks = []  # (назва, пройдено?, деталі)

    ok, details = check_data(args.cifar10c_dir)
    checks.append(("0. Дані CIFAR-10-C", ok, details))

    model, preprocess = build_model(args.model, checkpoint=args.checkpoint)
    model = model.to(device).eval()
    images, labels = load("clean", 0, args.cifar10c_dir, args.cifar10_dir)

    # 1) Перемішуємо мітки: правильна відповідь тепер випадкова -> очікуємо ~10% (1 з 10 класів).
    generator = torch.Generator().manual_seed(args.seed)
    shuffled = labels[torch.randperm(len(labels), generator=generator)]
    acc_shuffled = accuracy(model, preprocess, images, shuffled, device)
    checks.append(("1. Перемішані мітки → ≈10%", 0.08 <= acc_shuffled <= 0.12,
                   f"{acc_shuffled:.2%}"))

    # 2) Тренд по рівнях - беремо з результатів eval.py.
    detailed = pd.read_csv(args.results_dir / f"{run_name}_detailed.csv")
    by_sev = detailed.groupby("severity")["accuracy"].mean()
    decreasing = by_sev.is_monotonic_decreasing
    gap1 = by_sev[0] - by_sev[1]
    table = detailed[detailed["severity"] > 0].pivot(
        index="corruption", columns="severity", values="accuracy")
    not_monotonic = [c for c, row in table.iterrows() if not row.is_monotonic_decreasing]
    trend = " → ".join(f"{s}: {a:.1%}" for s, a in by_sev.items())
    checks.append(("2. Рівень 1 близький до чистого, далі падіння", decreasing,
                   f"середнє по 15 спотвореннях: {trend}; чистий − рівень 1 = {gap1:.1%}. "
                   f"Не строго монотонні окремо: {', '.join(not_monotonic) or 'немає'}"))

    # 3) Чиста точність зараз vs під час навчання (finetune.py зберігає її в чекпоінт).
    acc_clean = accuracy(model, preprocess, images, labels, device)
    if args.checkpoint is not None:
        trained = torch.load(args.checkpoint, map_location="cpu",
                             weights_only=True)["clean_test_accuracy"]
        checks.append(("3. Чиста точність = як під час навчання", abs(acc_clean - trained) < 0.002,
                       f"зараз {acc_clean:.2%}, під час навчання {trained:.2%}"))
    else:
        checks.append(("3. Чиста точність = як під час навчання", True,
                       f"{acc_clean:.2%} (модель без навчання - порівнювати нема з чим)"))

    lines = [f"### Перевірки здорового глузду: {run_name}", "",
             "| Перевірка | Результат | Деталі |", "|---|---|---|"]
    lines += [f"| {name} | {'✅' if ok else '❌'} | {d} |" for name, ok, d in checks]
    out = args.results_dir / f"{run_name}_sanity.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Збережено: {out}")


if __name__ == "__main__":
    main()
