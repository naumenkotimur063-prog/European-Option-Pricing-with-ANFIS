"""
Генерация цен Put-опционов через put-call parity из датасета коллов.

Put-call parity (европейские опционы):
    P = C - S + K × exp(-r × T)

Входные данные:  опционы_si_полный.csv  (только коллы, OPTIONTYPE='C')
Выходные данные: путы_si_parity.csv     (OPTIONTYPE='P', цены из parity)

Запуск в Colab:
    !python src/parser_puts_parity.py
"""

import os
import numpy as np
import pandas as pd


def сгенерировать_путы(
    путь_входного: str,
    путь_выходного: str,
    мин_цена: float = 1.0,
) -> pd.DataFrame:
    """
    Читает датасет коллов, вычисляет цены путов через put-call parity,
    возвращает и сохраняет датасет путов.

    Параметры:
        путь_входного  — путь к опционы_si_полный.csv
        путь_выходного — куда сохранить путы_si_parity.csv
        мин_цена       — отбрасывать путы с ценой < мин_цена (пунктов)
    """
    print('=' * 60)
    print('Загрузка коллов')
    df = pd.read_csv(путь_входного, parse_dates=['TRADEDATE', 'LASTDELDATE'])
    print(f'  Всего строк: {len(df):,}')

    коллы = df[df['OPTIONTYPE'] == 'C'].copy()
    print(f'  Коллов: {len(коллы):,}')

    # ── Put-call parity ───────────────────────────────────────────────────
    print('\nВычисление цен путов через put-call parity')
    print('  P = C - S + K × exp(-r × T)')

    коллы['цена_пута'] = (
        коллы['цена_опциона']
        - коллы['S']
        + коллы['K'] * np.exp(-коллы['r'] * коллы['T'])
    )

    # Отбрасываем отрицательные и слишком маленькие цены
    до = len(коллы)
    коллы = коллы[коллы['цена_пута'] >= мин_цена].copy()
    print(f'  Отброшено (цена < {мин_цена}): {до - len(коллы):,}')
    print(f'  Осталось путов: {len(коллы):,}')

    # ── Формируем датасет путов ───────────────────────────────────────────
    путы = коллы[[
        'TRADEDATE', 'SECID', 'S', 'K', 'T', 'r',
        'UNDERLYINGASSET', 'LASTDELDATE',
    ]].copy()

    путы['OPTIONTYPE']   = 'P'
    путы['цена_опциона'] = коллы['цена_пута'].values

    # Меняем SECID: B (Call) → A (Put)
    путы['SECID'] = путы['SECID'].str.replace(
        r'([Ss][Ii]\d+\.?\d*)([Bb])',
        lambda m: m.group(1) + ('A' if m.group(2).isupper() else 'a'),
        regex=True,
    )

    путы = путы.reset_index(drop=True)

    # ── Статистика ────────────────────────────────────────────────────────
    print(f'\nСтатистика цен путов (пунктов):')
    print(f'  мин:    {путы["цена_опциона"].min():.1f}')
    print(f'  медиана:{путы["цена_опциона"].median():.1f}')
    print(f'  макс:   {путы["цена_опциона"].max():.1f}')
    print(f'  период: {путы["TRADEDATE"].min().date()} — {путы["TRADEDATE"].max().date()}')

    # ── Сохранение ────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(путь_выходного) or '.', exist_ok=True)
    путы.to_csv(путь_выходного, index=False)
    print(f'\nСохранено: {путь_выходного}')

    return путы


if __name__ == '__main__':
    from google.colab import drive
    drive.mount('/drive')

    сгенерировать_путы(
        путь_входного='/drive/MyDrive/data_si/опционы_si_полный.csv',
        путь_выходного='/drive/MyDrive/data_si/путы_si_parity.csv',
        мин_цена=1.0,
    )
