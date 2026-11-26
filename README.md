# Стійкість моделей комп'ютерного зору до шуму, розмиття та погодних спотворень

Код експериментів: оцінка ResNet-50, ViT-S і CLIP zero-shot на CIFAR-10-C
(15 спотворень × 5 рівнів), метрики — точність, mCE, падіння точності відносно чистих даних.

## Структура

| Шлях | Що там |
|---|---|
| `src/cifar10c_data.py` | завантажувач даних: `load(corruption, severity)`, список спотворень |
| `src/model_zoo.py` | моделі (`resnet50`, `vit_s`, `clip_vit_b32`) і підготовка картинок |
| `src/finetune.py` | донавчання ImageNet-моделі на чистому CIFAR-10 (опція `--augmix`) |
| `src/eval.py` | оцінка будь-якого чекпоінта → `results/<run>_detailed.csv`, `<run>_summary.csv` |
| `src/compute_mce.py` | нормоване mCE і relative mCE для всіх моделей відносно базової |
| `src/sanity_checks.py` | перевірки здорового глузду + перевірка даних |
| `configs/` | налаштування донавчання (`resnet50_clean.yaml`, `resnet50_augmix.yaml`, `vit_s_clean.yaml`) |
| `notebooks/` | ноутбуки для графіків і аналізу |
| `results/` | CSV з результатами |
| `data/`, `checkpoints/` | датасети й ваги моделей (не в git) |

## Встановлення (Windows, Python 3.12, NVIDIA GPU)

```bash
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Дані

1. CIFAR-10-C: https://zenodo.org/records/2535967 → `CIFAR-10-C.tar` (2.9 ГБ,
   md5 `56bf5dcef84df0e2308c6dcbcbbd8499`). Розпакувати так, щоб вийшло `data/CIFAR-10-C/*.npy`.
2. Чистий CIFAR-10 скачується автоматично в `data/` при першому запуску.

Кожен файл `data/CIFAR-10-C/<спотворення>.npy` — масив 50000×32×32×3 (uint8):
5 рівнів по 10000 картинок підряд (рядки 0–9999 = рівень 1, …, 40000–49999 = рівень 5).
`labels.npy` — 50000 міток (мітки тестового CIFAR-10, повторені 5 разів).

Завантажувач:
```python
from cifar10c_data import load
images, labels = load("fog", 3)     # рівень 3: тензори 10000×3×32×32 (uint8) і 10000 міток
images, labels = load("clean", 0)   # severity 0 = чистий тест CIFAR-10
```

## Запуск

```bash
# 1. Донавчити ResNet-50 на чистому CIFAR-10 (5 епох, ~11 хв на RTX 4060 Ti)
python src/finetune.py --config configs/resnet50_clean.yaml --seed 42
# 2. Оцінити на CIFAR-10-C (~11 хв)
python src/eval.py --model resnet50 --checkpoint checkpoints/resnet50_clean.pt
# 3. Перевірки здорового глузду
python src/sanity_checks.py --model resnet50 --checkpoint checkpoints/resnet50_clean.pt
# 4. CLIP zero-shot (без навчання)
python src/eval.py --model clip_vit_b32
# 5. mCE відносно ResNet-50
python src/compute_mce.py --baseline resnet50_clean
```

Швидка перевірка, що все працює: додати до `eval.py` `--limit 500` (перші 500 картинок кожного рівня).

Формат `results/<run>_detailed.csv`:
`run, model, pretrain, augmix, seed, corruption, severity, accuracy, error, n_images`
(рядок `severity = 0` — чистий тест; `augmix` і `seed` беруться з чекпоінта).

## Для Насті: оцінка свого чекпоінта

```bash
# донавчання з AugMix (аугментації - у build_train_transform() у src/finetune.py)
python src/finetune.py --config configs/resnet50_augmix.yaml --seed 42
# оцінка: одна команда для будь-якого чекпоінта
python src/eval.py --model resnet50 --checkpoint checkpoints/resnet50_augmix.pt
```
Чекпоінт має бути словником `{"model": state_dict, "args": {...}, "clean_test_accuracy": ...}`
(так зберігає `finetune.py`). Якщо вчиш своїм кодом — збережи так само, з `args["augmix"]` і `args["seed"]`.

## Методика (коротко)

- ResNet-50 (`timm: resnet50`) і ViT-S (`timm: vit_small_patch16_224`) — ваги ImageNet,
  голова замінена на 10 класів, донавчання на чистому CIFAR-10 (RandomCrop 32 + pad 4, HorizontalFlip).
- Картинки збільшуються 32→224 (bicubic) на GPU **після** спотворення; нормалізація з конфігу моделі.
- CLIP ViT-B/32 (OpenAI) zero-shot, промпт `"a photo of a {class}."`.
- Оцінка: `model.eval()`, `torch.no_grad()`, `autocast` float16. Seed = 42.
- mCE: CE_c = Σ_s E(f,c,s) / Σ_s E(base,c,s), mCE = середнє по 15 спотвореннях (Hendrycks & Dietterich, 2019).

## Результати

| Модель | Чиста точність | Середня на 15 спотвореннях | Падіння |
|---|---|---|---|
| ResNet-50 (5 епох, seed 42) | 95.94% | 72.42% | 23.5 п.п. |

### Перевірки здорового глузду: resnet50_clean

| Перевірка | Результат | Деталі |
|---|---|---|
| 0. Дані CIFAR-10-C | ✅ | 19 файлів (15 + 4), форма 50000×32×32×3 uint8, labels 50000 |
| 1. Перемішані мітки → ≈10% | ✅ | 10.36% |
| 2. Рівень 1 близький до чистого, далі падіння | ✅ | середнє по 15 спотвореннях: 0: 95.9% → 1: 86.5% → 2: 80.3% → 3: 73.9% → 4: 65.4% → 5: 56.0%; чистий − рівень 1 = 9.5%. Не строго монотонні окремо: elastic_transform, glass_blur, snow |
| 3. Чиста точність = як під час навчання | ✅ | зараз 95.94%, під час навчання 95.94% |

Не строго монотонні по рівнях окремі спотворення (elastic_transform, glass_blur, snow) — особливість самого CIFAR-10-C, у середньому точність падає монотонно.
