"""Допоміжні функції: відтворюваність (seed) і вибір пристрою."""

import random

import numpy as np
import torch


def set_seed(seed=42):
    """Фіксуємо всі генератори випадкових чисел, щоб результати повторювались."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """Відеокарта (cuda), якщо вона є, інакше процесор (cpu)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    print("[!] CUDA не знайдено - рахуємо на процесорі, це буде дуже повільно.")
    return torch.device("cpu")
