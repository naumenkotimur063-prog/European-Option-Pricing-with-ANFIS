"""
Обучение ANFIS моделей оценки опционов Si.

Запуск:
    python train_anfis.py                  # обе модели (Call + Put)
    python train_anfis.py --тип call       # только Call
    python train_anfis.py --тип put        # только Put
    python train_anfis.py --функций 2      # 2 MF на вход (16 правил, быстрее)

Обучение:
  - Оптимизатор: Adam
  - Scheduler:   ReduceLROnPlateau (patience=15, factor=0.5)
  - Early stopping: patience=40 эпох без улучшения val loss
  - Клиппинг градиентов: max_norm=1.0
  - Лучшая модель по val loss сохраняется как {тип}_лучшая.pt
"""

import json
import os
import sys

# Google Drive path for Colab
if os.path.exists('/drive/MyDrive'):
    sys.path.append('/drive/MyDrive')

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from anfis_model import ANFIS

# Нормализованные колонки признаков в CSV (суффикс _н)
ПРИЗНАКИ_Н = ['S_н', 'K_н', 'T_н', 'r_н', 'm_н', 'iv_atm_н']
ЦЕЛЬ_Н = 'цена_опциона_н'


# ---------------------------------------------------------------------------
# Загрузка данных
# ---------------------------------------------------------------------------

def загрузить_данные(папка: str, тип: str) -> tuple[dict, dict]:
    """
    Читает CSV-файлы подготовленных данных и возвращает тензоры PyTorch.

    Возвращает:
        наборы   — {split: (X, y)}  для обучения
        S_наборы — {split: S_array} для восстановления цены (цена = S * exp(...))
    """
    наборы = {}
    S_наборы = {}
    for имя in ('train', 'val', 'test'):
        путь = os.path.join(папка, f'{тип}_{имя}.csv')
        if not os.path.exists(путь):
            raise FileNotFoundError(
                f'Файл не найден: {путь}\n'
                f'Сначала выполните: python data_prep.py'
            )
        df = pd.read_csv(путь)
        X = torch.FloatTensor(df[ПРИЗНАКИ_Н].values)
        y = torch.FloatTensor(df[ЦЕЛЬ_Н].values).unsqueeze(1)
        наборы[имя] = (X, y)
        S_наборы[имя] = df['S'].values.reshape(-1, 1).astype(np.float32)

    return наборы, S_наборы


# ---------------------------------------------------------------------------
# Обучение одной модели
# ---------------------------------------------------------------------------

def обучить(
    модель: ANFIS,
    наборы: dict,
    *,
    эпохи: int = 500,
    lr: float = 0.01,
    batch_size: int = 512,
    patience: int = 40,
    папка: str = 'models',
    имя: str = 'anfis',
) -> dict:
    """
    Обучает модель с Adam + ReduceLROnPlateau + early stopping.
    Сохраняет лучшую (по val loss) модель в {папка}/{имя}_лучшая.pt.

    Возвращает историю потерь {'train_loss': [...], 'val_loss': [...]}.
    """
    os.makedirs(папка, exist_ok=True)
    путь_лучшей = os.path.join(папка, f'{имя}_лучшая.pt')

    X_train, y_train = наборы['train']
    X_val,   y_val   = наборы['val']

    загрузчик = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=batch_size,
        shuffle=True,
    )

    оптимизатор = torch.optim.Adam(модель.parameters(), lr=lr)
    планировщик = torch.optim.lr_scheduler.ReduceLROnPlateau(
        оптимизатор,
        mode='min',
        patience=15,
        factor=0.5,
        min_lr=1e-6,
    )
    критерий = nn.MSELoss()

    история = {'train_loss': [], 'val_loss': []}
    лучший_val = float('inf')
    без_улучшений = 0

    print(f'\n{"─" * 60}')
    print(f'  Обучение: {имя.upper()}')
    print(f'  Train: {len(X_train):,}  |  Val: {len(X_val):,}')
    print(f'  Эпох: {эпохи}  |  Batch: {batch_size}  |  LR: {lr}')
    print(f'{"─" * 60}')

    for эпоха in range(1, эпохи + 1):

        # ── Обучение ──────────────────────────────────────────────────────
        модель.train()
        потери_батчей = []
        for X_b, y_b in загрузчик:
            оптимизатор.zero_grad()
            потеря = критерий(модель(X_b), y_b)
            потеря.backward()
            nn.utils.clip_grad_norm_(модель.parameters(), max_norm=1.0)
            оптимизатор.step()
            потери_батчей.append(потеря.item())

        train_loss = float(np.mean(потери_батчей))

        # ── Валидация ─────────────────────────────────────────────────────
        модель.eval()
        with torch.no_grad():
            val_loss = критерий(модель(X_val), y_val).item()

        планировщик.step(val_loss)
        история['train_loss'].append(train_loss)
        история['val_loss'].append(val_loss)

        # ── Логирование ───────────────────────────────────────────────────
        if эпоха == 1 or эпоха % 25 == 0:
            lr_текущий = оптимизатор.param_groups[0]['lr']
            print(f'  Эпоха {эпоха:4d} | '
                  f'Train: {train_loss:.6f} | '
                  f'Val: {val_loss:.6f} | '
                  f'LR: {lr_текущий:.2e}')

        # ── Early stopping ────────────────────────────────────────────────
        if val_loss < лучший_val - 1e-7:
            лучший_val = val_loss
            без_улучшений = 0
            torch.save(модель.state_dict(), путь_лучшей)
        else:
            без_улучшений += 1
            if без_улучшений >= patience:
                print(f'\n  Early stopping на эпохе {эпоха} '
                      f'(лучший val loss: {лучший_val:.6f})')
                break

    # Загружаем лучшие веса
    модель.load_state_dict(torch.load(путь_лучшей))
    print(f'  Лучшая модель загружена из {путь_лучшей}')

    return история


# ---------------------------------------------------------------------------
# Оценка качества
# ---------------------------------------------------------------------------

def оценить(
    модель: ANFIS,
    наборы: dict,
    скалер_y,
    имя: str,
) -> dict:
    """
    Оценивает модель на train / val / test.
    Метрики вычисляются в ОРИГИНАЛЬНЫХ единицах (пунктах).

    Возвращает словарь:
        { 'train': {'MAE':..., 'RMSE':..., 'MAPE':..., 'R2':...}, ... }
    """
    модель.eval()
    метрики = {}

    print(f'\n  Метрики {имя.upper()} (в пунктах):')
    print(f'  {"Набор":<8} {"MAE":>8} {"RMSE":>8} {"MAPE%":>8} {"R²":>8}')
    print(f'  {"─"*40}')

    for набор in ('train', 'val', 'test'):
        X, y = наборы[набор]
        with torch.no_grad():
            y_pred_н = модель(X).numpy()

        # inverse_transform возвращает log(цена), применяем exp для пунктов
        y_ист  = np.exp(скалер_y.inverse_transform(y.numpy()))
        y_pred = np.exp(скалер_y.inverse_transform(y_pred_н))

        mae  = float(np.mean(np.abs(y_ист - y_pred)))
        rmse = float(np.sqrt(np.mean((y_ист - y_pred) ** 2)))
        mape = float(np.mean(
            np.abs((y_ист - y_pred) / np.clip(np.abs(y_ист), 1, None))
        ) * 100)
        ss_res = np.sum((y_ист - y_pred) ** 2)
        ss_tot = np.sum((y_ист - y_ист.mean()) ** 2)
        r2 = float(1 - ss_res / (ss_tot + 1e-10))

        метрики[набор] = {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}
        print(f'  {набор:<8} {mae:>8.1f} {rmse:>8.1f} {mape:>8.2f} {r2:>8.4f}')

    return метрики


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------

def сохранить_графики(история: dict, наборы: dict, модель: ANFIS,
                      скалер_y, имя: str, папка: str):
    """Кривая обучения + scatter предсказание vs факт (test)."""
    os.makedirs(папка, exist_ok=True)

    # ── Кривая обучения ───────────────────────────────────────────────────
    рис, ос = plt.subplots(figsize=(10, 4))
    ос.plot(история['train_loss'], label='Train Loss', alpha=0.8)
    ос.plot(история['val_loss'],   label='Val Loss',   alpha=0.8)
    ос.set_xlabel('Эпоха')
    ос.set_ylabel('MSE Loss (нормализованный)')
    ос.set_title(f'Кривая обучения — ANFIS {имя.upper()}')
    ос.legend()
    ос.grid(True, alpha=0.3)
    рис.tight_layout()
    рис.savefig(os.path.join(папка, f'{имя}_обучение.png'), dpi=150)
    plt.close(рис)

    # ── Scatter: предсказание vs факт (test) ─────────────────────────────
    X_test, y_test = наборы['test']
    модель.eval()
    with torch.no_grad():
        y_pred_н = модель(X_test).numpy()

    y_ист  = np.exp(скалер_y.inverse_transform(y_test.numpy())).flatten()
    y_pred = np.exp(скалер_y.inverse_transform(y_pred_н)).flatten()

    # Ограничиваем до 5000 точек для читаемости
    idx = np.random.choice(len(y_ист), min(5000, len(y_ист)), replace=False)

    рис, ос = plt.subplots(figsize=(7, 7))
    ос.scatter(y_ист[idx], y_pred[idx], alpha=0.15, s=8, c='steelblue')
    lim = max(y_ист[idx].max(), y_pred[idx].max()) * 1.05
    ос.plot([0, lim], [0, lim], 'r--', lw=1.5, label='Идеал')
    ос.set_xlabel('Факт (пунктов)')
    ос.set_ylabel('Предсказание (пунктов)')
    ос.set_title(f'Факт vs Предсказание — ANFIS {имя.upper()} (Test)')
    ос.legend()
    ос.grid(True, alpha=0.3)
    рис.tight_layout()
    рис.savefig(os.path.join(папка, f'{имя}_scatter.png'), dpi=150)
    plt.close(рис)

    print(f'  Графики сохранены: {имя}_обучение.png, {имя}_scatter.png')


# ---------------------------------------------------------------------------
# Главный пайплайн
# ---------------------------------------------------------------------------

def обучить_модели(
    типы: list[str] = ('call', 'put'),
    папка_данных: str = 'prepared_data',
    папка_моделей: str = 'models',
    n_функций: int = 3,
    эпохи: int = 500,
    lr: float = 0.01,
    batch_size: int = 512,
    patience: int = 40,
) -> dict:
    """
    Обучает ANFIS для каждого типа из `типы`.
    Сохраняет модели, графики и метрики в папку_моделей/.
    """
    os.makedirs(папка_моделей, exist_ok=True)
    все_метрики = {}

    for тип in типы:
        print(f'\n{"═" * 60}')
        print(f'  МОДЕЛЬ: {тип.upper()}')
        print(f'{"═" * 60}')

        # Данные
        путь_скалера = os.path.join(папка_данных, f'скалер_y_{тип}.pkl')
        if not os.path.exists(путь_скалера):
            print(f'  Нет данных для {тип.upper()}, пропускаем.')
            continue
        try:
            наборы, _ = загрузить_данные(папка_данных, тип)
        except FileNotFoundError as e:
            print(f'  {e}')
            continue
        скалер_y = joblib.load(путь_скалера)

        # Модель
        модель = ANFIS(n_входов=len(ПРИЗНАКИ_Н), n_функций=n_функций)

        # Обучение
        история = обучить(
            модель, наборы,
            эпохи=эпохи, lr=lr, batch_size=batch_size,
            patience=patience,
            папка=папка_моделей, имя=тип,
        )

        # Оценка
        метрики = оценить(модель, наборы, скалер_y, тип)
        все_метрики[тип] = метрики

        # Графики
        сохранить_графики(история, наборы, модель, скалер_y, тип, папка_моделей)

        # Финальный checkpoint
        torch.save(
            {
                'состояние': модель.state_dict(),
                'n_входов': модель.n_входов,
                'n_функций': модель.n_функций,
                'метрики': метрики,
            },
            os.path.join(папка_моделей, f'{тип}_финал.pt'),
        )
        print(f'  Модель сохранена: {тип}_финал.pt')

    # Сводные метрики
    путь_метрик = os.path.join(папка_моделей, 'метрики.json')
    with open(путь_метрик, 'w', encoding='utf-8') as f:
        json.dump(все_метрики, f, ensure_ascii=False, indent=2)
    print(f'\nМетрики сохранены: {путь_метрик}')

    return все_метрики


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    from google.colab import drive
    drive.mount('/drive')

    обучить_модели(
        типы=['call', 'put'],
        папка_данных='/drive/MyDrive/prepared_data',
        папка_моделей='/drive/MyDrive/models',
        n_функций=2,
        эпохи=1000,
        lr=0.01,
        batch_size=512,
        patience=80,
    )
