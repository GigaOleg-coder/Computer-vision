"""Нормоване mCE за Hendrycks & Dietterich (2019) для кількох моделей.

Формули (E - похибка = 1 - точність, f - модель, base - базова модель, c - спотворення, s - рівень):
    CE_c(f)          = sum_s E(f, c, s) / sum_s E(base, c, s)
    mCE(f)           = середнє CE_c(f) по 15 спотвореннях
    Relative CE_c(f) = sum_s [E(f, c, s) - E(f, clean)] / sum_s [E(base, c, s) - E(base, clean)]
    Relative mCE(f)  = середнє Relative CE_c(f)
Базова модель за визначенням має mCE = 100%. У статті Hendrycks базова - AlexNet;
для CIFAR-10 зазвичай беруть свою базову модель (тут за замовчуванням resnet50_clean).

Запуск (після eval.py для всіх моделей):
    python src/compute_mce.py --baseline resnet50_clean
"""

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default=REPO_ROOT / "results", type=Path)
    p.add_argument("--baseline", default="resnet50_clean", help="run-name базової моделі")
    args = p.parse_args()

    # Збираємо всі детальні таблиці в одну.
    files = sorted(args.results_dir.glob("*_detailed.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if args.baseline not in set(df["run"]):
        raise SystemExit(f"Немає результатів базової моделі '{args.baseline}' у {args.results_dir}")

    clean_err = df[df["severity"] == 0].set_index("run")["error"]
    corr = df[df["severity"] > 0].copy()
    corr["error_minus_clean"] = corr["error"] - corr["run"].map(clean_err)

    # Сума похибок по 5 рівнях для кожної пари (модель, спотворення).
    sums = corr.groupby(["run", "corruption"])[["error", "error_minus_clean"]].sum()
    base = sums.loc[args.baseline]  # ті самі суми для базової моделі

    per_corruption = sums.copy()
    # .div(..., level="corruption") - ділимо кожну модель на базову по тому ж спотворенню.
    per_corruption["CE"] = sums["error"].div(base["error"], level="corruption")
    per_corruption["relative_CE"] = sums["error_minus_clean"].div(
        base["error_minus_clean"], level="corruption")
    per_corruption = per_corruption.reset_index()

    summary = per_corruption.groupby("run").agg(
        mCE=("CE", "mean"), relative_mCE=("relative_CE", "mean")).reset_index()
    summary["clean_error"] = summary["run"].map(clean_err)
    summary["baseline"] = args.baseline

    per_corruption.to_csv(args.results_dir / "mce_per_corruption.csv", index=False)
    summary.to_csv(args.results_dir / "mce_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
