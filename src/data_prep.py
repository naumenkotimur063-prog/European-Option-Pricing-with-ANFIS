"""
Подготовка данных для обучения ANFIS моделей оценки опционов Si.

Pipeline:
  1. Загрузка сырых данных из парсера
  2. Вычисление moneyness и классификация OTM / ATM / ITM
  3. Удаление нарушений no-arbitrage bounds
  4. Хронологическое разбиение 70% train / 15% val / 15% test
  5. Балансировка обучающей выборки по moneyness
  6. Нормализация входов в [0, 1] (MinMaxScaler)
  7. Раздельная подготовка для Call и Put
  8. Сохранение CSV и скалеров

Входные признаки: S, K, T, r
Целевая переменная: цена_опциона (пунктов)
"""

import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm as scipy_norm
from sklearn.preprocessing import MinMaxScaler

# Входные признаки модели
ПРИЗНАКИ = ['S', 'K', 'T', 'r', 'm', 'iv_atm']
ЦЕЛЬ = 'цена_опциона'

# Порог ATM: |ln(S/K)| ≤ ПОРОГ_ATM
ПОРОГ_ATM = 0.02


# ---------------------------------------------------------------------------
# Шаг 1: Точная ATM Implied Volatility (Newton-Raphson по Блэк-Шоулзу)
# ---------------------------------------------------------------------------

def _bs_call(S, K, T, r, sigma):
    """Цена колла по Блэк-Шоулзу (векторизованная)."""
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return S * scipy_norm.cdf(d1) - K * np.exp(-r * T) * scipy_norm.cdf(d2)


def _bs_vega(S, K, T, r, sigma):
    """Вега колла по Блэк-Шоулзу (векторизованная)."""
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    return S * scipy_norm.pdf(d1) * sqrt_T


def _iv_newton(C, S, K, T, r, макс_итер=50, тол=1e-6):
    """
    Векторизованный Newton-Raphson для implied volatility.
    Возвращает np.nan где IV не сошлась или нереальна.
    """
    sigma = np.full(len(C), 0.3)
    valid = (T > 1 / 365) & (S > 0) & (K > 0) & (C > 0)

    for _ in range(макс_итер):
        price = _bs_call(S, K, T, r, sigma)
        vega = _bs_vega(S, K, T, r, sigma)
        delta = np.where(valid & (vega > 1e-8), (price - C) / vega, 0.0)
        sigma = np.clip(sigma - delta, 1e-6, 10.0)

    price_final = _bs_call(S, K, T, r, sigma)
    сошлась = valid & (np.abs(price_final - C) < тол * S) & (sigma > 0.01) & (sigma < 5.0)
    result = sigma.copy()
    result[~сошлась] = np.nan
    return result


def вычислить_atm_iv(df: pd.DataFrame) -> pd.DataFrame:
    """
    Точная дневная ATM implied volatility через Newton-Raphson (Блэк-Шоулз).

    Алгоритм:
      1. Берём near-ATM коллы (|m| < 0.05, T > 1/365)
      2. Считаем точную IV для каждой строки (Newton-Raphson)
      3. Медиана по дням → дневной ATM IV ряд
      4. Лаг на 1 день (не используем сегодняшние цены как вход)
      5. Добавляем колонку iv_atm в df
    """
    маска = (
        (df['OPTIONTYPE'] == 'C') &
        (df['m'].abs() < 0.05) &
        (df['T'] > 1 / 365)
    )
    atm = df[маска].copy()
    print(f'  Near-ATM коллов для расчёта IV: {len(atm):,}')

    atm['iv'] = _iv_newton(
        atm['цена_опциона'].values,
        atm['S'].values,
        atm['K'].values,
        atm['T'].values,
        atm['r'].values,
    )
    atm = atm[~np.isnan(atm['iv'])]
    print(f'  IV сошлась для: {len(atm):,} строк')

    дн_iv = (
        atm.groupby('TRADEDATE')['iv']
        .median()
        .sort_index()
        .reset_index(name='iv_atm')
    )

    # Сдвиг на 1 день: используем вчерашний IV как признак сегодня
    дн_iv['iv_atm'] = дн_iv['iv_atm'].shift(1)
    дн_iv['iv_atm'] = дн_iv['iv_atm'].fillna(дн_iv['iv_atm'].median())

    df = df.merge(дн_iv, on='TRADEDATE', how='left')
    df['iv_atm'] = df['iv_atm'].fillna(df['iv_atm'].median())

    print(f'  iv_atm: мин={df["iv_atm"].min():.3f}  '
          f'медиана={df["iv_atm"].median():.3f}  '
          f'макс={df["iv_atm"].max():.3f}')
    return df


# ---------------------------------------------------------------------------
# Шаг 2: Moneyness
# ---------------------------------------------------------------------------

def добавить_moneyness(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет колонки m = ln(S/K) и moneyness (OTM / ATM / ITM).

    Для Call:  ITM ↔ m > +ПОРОГ,  OTM ↔ m < -ПОРОГ
    Для Put:   ITM ↔ m < -ПОРОГ,  OTM ↔ m > +ПОРОГ
    """
    df = df.copy()
    df['m'] = np.log(df['S'] / df['K'])

    df['moneyness'] = 'ATM'  # по умолчанию

    маска_c = df['OPTIONTYPE'] == 'C'
    маска_p = df['OPTIONTYPE'] == 'P'

    df.loc[маска_c & (df['m'] > ПОРОГ_ATM), 'moneyness'] = 'ITM'
    df.loc[маска_c & (df['m'] < -ПОРОГ_ATM), 'moneyness'] = 'OTM'

    df.loc[маска_p & (df['m'] < -ПОРОГ_ATM), 'moneyness'] = 'ITM'
    df.loc[маска_p & (df['m'] > ПОРОГ_ATM), 'moneyness'] = 'OTM'

    return df


# ---------------------------------------------------------------------------
# Шаг 2: No-arbitrage фильтр
# ---------------------------------------------------------------------------

def удалить_арбитраж(df: pd.DataFrame) -> pd.DataFrame:
    """
    Удаляет строки, нарушающие безарбитражные границы:

      Call: max(S - K·e^{-rT}, 0) ≤ C ≤ S
      Put:  max(K·e^{-rT} - S, 0) ≤ P ≤ K·e^{-rT}
    """
    df = df.copy()
    пв = df['K'] * np.exp(-df['r'] * df['T'])  # приведённый страйк

    маска_c = df['OPTIONTYPE'] == 'C'
    маска_p = df['OPTIONTYPE'] == 'P'

    цена = df['цена_опциона']

    нижняя_c = np.maximum(df['S'] - пв, 0)
    верхняя_c = df['S']
    ок_c = маска_c & (цена >= нижняя_c) & (цена <= верхняя_c)

    нижняя_p = np.maximum(пв - df['S'], 0)
    верхняя_p = пв
    ок_p = маска_p & (цена >= нижняя_p) & (цена <= верхняя_p)

    маска_ок = ок_c | ок_p
    удалено = (~маска_ок).sum()
    print(f'  Удалено нарушений no-arbitrage: {удалено:,} '
          f'({100 * удалено / len(df):.1f}%)')

    return df[маска_ок].copy().reset_index(drop=True)


# ---------------------------------------------------------------------------
# Шаг 3: Хронологическое разбиение
# ---------------------------------------------------------------------------

def хронологическое_разбиение(
    df: pd.DataFrame,
    доля_train: float = 0.70,
    доля_val: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Разбивает по уникальным торговым датам, чтобы исключить утечку данных.
    Все записи одного дня попадают в один раздел.
    """
    даты = sorted(df['TRADEDATE'].unique())
    n = len(даты)

    i_train = int(n * доля_train)
    i_val = int(n * (доля_train + доля_val))

    даты_train = даты[:i_train]
    даты_val = даты[i_train:i_val]
    даты_test = даты[i_val:]

    train = df[df['TRADEDATE'].isin(даты_train)].copy()
    val = df[df['TRADEDATE'].isin(даты_val)].copy()
    test = df[df['TRADEDATE'].isin(даты_test)].copy()

    print(f'  Train: {len(train):>8,} записей  '
          f'({pd.Timestamp(даты_train[0]).date()} — {pd.Timestamp(даты_train[-1]).date()})')
    print(f'  Val:   {len(val):>8,} записей  '
          f'({pd.Timestamp(даты_val[0]).date()} — {pd.Timestamp(даты_val[-1]).date()})')
    print(f'  Test:  {len(test):>8,} записей  '
          f'({pd.Timestamp(даты_test[0]).date()} — {pd.Timestamp(даты_test[-1]).date()})')

    return train, val, test


# ---------------------------------------------------------------------------
# Шаг 4: Балансировка по moneyness
# ---------------------------------------------------------------------------

def сбалансировать(
    df: pd.DataFrame,
    пропорции: dict | None = None,
    макс_записей: int = 120_000,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Стратифицированная выборка по moneyness.

    По умолчанию: 40% OTM / 30% ATM / 30% ITM.
    Если какой-то категории меньше нужного — берётся всё что есть.
    """
    if пропорции is None:
        пропорции = {'OTM': 0.40, 'ATM': 0.30, 'ITM': 0.30}

    части = []
    for кат, доля in пропорции.items():
        подм = df[df['moneyness'] == кат]
        нужно = int(макс_записей * доля)
        если_меньше = len(подм) < нужно
        выборка = подм if если_меньше else подм.sample(n=нужно, random_state=random_state)
        части.append(выборка)
        print(f'    {кат}: {len(подм):,} доступно → взято {len(выборка):,}'
              + (' (все)' if если_меньше else ''))

    результат = pd.concat(части, ignore_index=True)
    print(f'  Итого после балансировки: {len(результат):,}')
    return результат


# ---------------------------------------------------------------------------
# Главный pipeline
# ---------------------------------------------------------------------------

def подготовить_данные(
    путь_к_csv: str,
    папка_вывода: str = 'prepared_data',
    путь_к_путам: str | None = None,
) -> dict[str, dict]:
    """
    Полный pipeline подготовки данных.

    Возвращает:
        {
          'call': {
              'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test',
              'скалер_X', 'скалер_y'
          },
          'put': { ... }
        }

    Параллельно сохраняет CSV и скалеры в папку_вывода/.
    """
    os.makedirs(папка_вывода, exist_ok=True)

    # ── Загрузка ──────────────────────────────────────────────────────────
    print('=' * 60)
    print('Загрузка данных')
    df = pd.read_csv(путь_к_csv, parse_dates=['TRADEDATE', 'LASTDELDATE'])
    print(f'  Загружено: {len(df):,} строк')

    df = df[df['OPTIONTYPE'].isin(['C', 'P'])].copy()
    df = df.dropna(subset=['S', 'K', 'T', 'r', ЦЕЛЬ])
    df = df[(df[['S', 'K', 'T', 'r']] > 0).all(axis=1)]
    df = df[df[ЦЕЛЬ] > 0]
    print(f'  После базовой чистки: {len(df):,}')

    # ── Если переданы путы из parity — подгружаем и заменяем P в df ──────
    if путь_к_путам and os.path.exists(путь_к_путам):
        print(f'\nЗагрузка путов из parity: {путь_к_путам}')
        df_путы = pd.read_csv(путь_к_путам, parse_dates=['TRADEDATE', 'LASTDELDATE'])
        df_путы = df_путы.dropna(subset=['S', 'K', 'T', 'r', ЦЕЛЬ])
        df_путы = df_путы[(df_путы[['S', 'K', 'T', 'r']] > 0).all(axis=1)]
        df_путы = df_путы[df_путы[ЦЕЛЬ] > 0]
        print(f'  Путов загружено: {len(df_путы):,}')
        # Оставляем только коллы из основного df, путы берём из parity
        df = pd.concat([df[df['OPTIONTYPE'] == 'C'], df_путы], ignore_index=True)
        print(f'  Итого после объединения: {len(df):,}')

    # ── Moneyness ─────────────────────────────────────────────────────────
    print('\nВычисление moneyness')
    df = добавить_moneyness(df)
    print(f'  Распределение:\n{df["moneyness"].value_counts().to_string()}')

    # ── ATM Implied Volatility ────────────────────────────────────────────
    print('\nРасчёт ATM implied volatility (лаг 1 день)')
    df = вычислить_atm_iv(df)

    # ── No-arbitrage ──────────────────────────────────────────────────────
    print('\nФильтр no-arbitrage')
    df = удалить_арбитраж(df)

    # ── Раздельная подготовка Call / Put ──────────────────────────────────
    результаты: dict[str, dict] = {}

    для_типов = [('C', 'call'), ('P', 'put')]

    for код, метка in для_типов:
        print(f'\n{"=" * 60}')
        print(f'  Тип: {метка.upper()} (OPTIONTYPE = {код!r})')
        print(f'{"=" * 60}')

        подм = df[df['OPTIONTYPE'] == код].copy()
        print(f'  Записей: {len(подм):,}')

        if подм.empty:
            print('  Нет данных, пропускаем.')
            continue

        # Разбиение
        print('\nХронологическое разбиение:')
        train, val, test = хронологическое_разбиение(подм)

        # Балансировка обучающей выборки
        print('\nБалансировка train:')
        train = сбалансировать(train)

        # ── log(цена) + нормализация ──────────────────────────────────────
        print('\nЛог-преобразование цены + нормализация [0, 1]')
        for набор in (train, val, test):
            набор[f'log_{ЦЕЛЬ}'] = np.log(набор[ЦЕЛЬ].values)

        скалер_X = MinMaxScaler()
        скалер_y = MinMaxScaler()

        X_train = скалер_X.fit_transform(train[ПРИЗНАКИ].values)
        y_train = скалер_y.fit_transform(train[[f'log_{ЦЕЛЬ}']].values)

        X_val = скалер_X.transform(val[ПРИЗНАКИ].values)
        y_val = скалер_y.transform(val[[f'log_{ЦЕЛЬ}']].values)

        X_test = скалер_X.transform(test[ПРИЗНАКИ].values)
        y_test = скалер_y.transform(test[[f'log_{ЦЕЛЬ}']].values)

        # ── Сохранение скалеров ───────────────────────────────────────────
        joblib.dump(скалер_X, os.path.join(папка_вывода, f'скалер_X_{метка}.pkl'))
        joblib.dump(скалер_y, os.path.join(папка_вывода, f'скалер_y_{метка}.pkl'))

        # ── Сохранение наборов данных ─────────────────────────────────────
        for набор_df, X, y, имя in [
            (train, X_train, y_train, 'train'),
            (val,   X_val,   y_val,   'val'),
            (test,  X_test,  y_test,  'test'),
        ]:
            сохр = набор_df.reset_index(drop=True).copy()
            for i, признак in enumerate(ПРИЗНАКИ):
                сохр[f'{признак}_н'] = X[:, i]
            сохр[f'{ЦЕЛЬ}_н'] = y[:, 0]
            путь = os.path.join(папка_вывода, f'{метка}_{имя}.csv')
            сохр.to_csv(путь, index=False)

        print(f'  Данные сохранены в {папка_вывода}/')

        результаты[метка] = {
            'X_train': X_train, 'y_train': y_train,
            'X_val':   X_val,   'y_val':   y_val,
            'X_test':  X_test,  'y_test':  y_test,
            'скалер_X': скалер_X,
            'скалер_y': скалер_y,
        }

    print(f'\n{"=" * 60}')
    print('Подготовка данных завершена.')
    return результаты


if __name__ == '__main__':
    from google.colab import drive
    drive.mount('/drive')

    подготовить_данные(
        путь_к_csv='/drive/MyDrive/data_si/опционы_si_полный.csv',
        папка_вывода='/drive/MyDrive/prepared_data',
        путь_к_путам='/drive/MyDrive/data_si/путы_si_parity.csv',
    )
