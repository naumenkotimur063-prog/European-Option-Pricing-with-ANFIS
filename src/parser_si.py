import asyncio
import os
import re
import time
from datetime import date, datetime, timedelta

import aiohttp
import pandas as pd
import nest_asyncio
nest_asyncio.apply()


# ---------------------------------------------------------------------------
# Ключевая ставка ЦБ РФ
# ---------------------------------------------------------------------------
СТАВКИ_ЦБ = [
    ('2021-10-25', 0.0750),
    ('2021-12-20', 0.0850),
    ('2022-02-14', 0.0950),
    ('2022-02-28', 0.2000),
    ('2022-04-11', 0.1700),
    ('2022-05-04', 0.1400),
    ('2022-05-27', 0.1100),
    ('2022-06-14', 0.0950),
    ('2022-07-25', 0.0800),
    ('2022-09-19', 0.0750),
    ('2023-07-24', 0.0850),
    ('2023-08-15', 0.1200),
    ('2023-09-18', 0.1300),
    ('2023-10-30', 0.1500),
    ('2023-12-18', 0.1600),
    ('2024-07-26', 0.1800),
    ('2024-09-16', 0.1900),
    ('2024-10-28', 0.2100),
]

КОЛОНКИ_ФЬЮЧЕРСА = 'TRADEDATE,SECID,SETTLEPRICE'
МАКС_СОЕДИНЕНИЙ  = 8

ПУСТЫЕ_КОЛОНКИ = [
    'TRADEDATE', 'SECID', 'OPTIONTYPE', 'S', 'K',
    'T', 'r', 'цена_опциона', 'UNDERLYINGASSET', 'LASTDELDATE',
]


class ПарсерОпционовSi:
    """
    Парсер исторических данных по опционам Si с MOEX ISS API.

    Использование:
        парсер = ПарсерОпционовSi('2022-01-01', '2026-01-01')
        df = парсер.собрать_данные()
    """

    МЕСЯЦ_К_НОМЕРУ = {
        'A': 1, 'B': 2,  'C': 3,  'D': 4,
        'E': 5, 'F': 6,  'G': 7,  'H': 8,
        'I': 9, 'J': 10, 'K': 11, 'L': 12,
    }

    # Si futures are quarterly only: Mar(H), Jun(M), Sep(U), Dec(Z)
    МЕСЯЦ_К_ФЬЮЧЕРСУ = {
        1: 'H', 2: 'H', 3: 'H',
        4: 'M', 5: 'M', 6: 'M',
        7: 'U', 8: 'U', 9: 'U',
        10: 'Z', 11: 'Z', 12: 'Z',
    }

    _RE = re.compile(
        r'^([A-Za-z]{2})(\d+\.?\d*)([A-BabAB])([A-La-l])(\d)([A-Da-d]?)$'
    )

    _ЦЕНА_КОЛОНКИ = ['SETTLEPRICE', 'WAPRICE', 'CLOSE', 'LAST', 'PREVPRICE']

    def __init__(self, дата_начала: str, дата_конца: str,
                 папка_данных: str = 'data_si',
                 параллельно: int = МАКС_СОЕДИНЕНИЙ):
        self.дата_начала  = дата_начала
        self.дата_конца   = дата_конца
        self.папка_данных = папка_данных
        self.параллельно  = параллельно
        os.makedirs(папка_данных, exist_ok=True)
        self._кэш_фьючерсов: dict[tuple[str, str], float] = {}

    # ------------------------------------------------------------------
    # Ставка ЦБ
    # ------------------------------------------------------------------

    def _ставка_цб(self, дата: str) -> float:
        дата_dt = datetime.strptime(дата, '%Y-%m-%d')
        ставка = СТАВКИ_ЦБ[0][1]
        for д, з in СТАВКИ_ЦБ:
            if datetime.strptime(д, '%Y-%m-%d') <= дата_dt:
                ставка = з
            else:
                break
        return ставка

    # ------------------------------------------------------------------
    # Парсинг SECID (moex.com/s205)
    # ------------------------------------------------------------------

    def _разобрать_secid(self, secid: str) -> dict | None:
        m = self._RE.match(secid)
        if not m:
            return None

        base      = m.group(1)  # preserve original casing: 'Si', not 'SI'
        страйк    = float(m.group(2))
        тип_буква = m.group(3).upper()
        мес_буква = m.group(4).upper()
        год_цифра = int(m.group(5))
        нед_буква = m.group(6).upper() or None

        optiontype = 'C' if тип_буква == 'B' else 'P'
        месяц      = self.МЕСЯЦ_К_НОМЕРУ.get(мес_буква)
        if месяц is None:
            return None

        год     = 2020 + год_цифра
        код_мес = self.МЕСЯЦ_К_ФЬЮЧЕРСУ.get(месяц)
        if код_мес is None:
            return None

        return {
            'strike':        страйк,
            'optiontype':    optiontype,
            'month':         месяц,
            'year':          год,
            'week':          нед_буква,
            'futures_secid': f'{base}{код_мес}{год_цифра}',
            'lastdeldate':   self._дата_экспирации(год, месяц, нед_буква),
        }

    def _дата_экспирации(self, год: int, месяц: int,
                          нед_буква: str | None) -> date:
        if нед_буква is None:
            целевое = date(год, месяц, 15)
            while целевое.weekday() >= 5:
                целевое -= timedelta(days=1)
            return целевое
        else:
            номер = ord(нед_буква) - ord('A') + 1
            д = date(год, месяц, 1)
            while д.weekday() != 4:
                д += timedelta(days=1)
            return д + timedelta(weeks=номер - 1)

    # ------------------------------------------------------------------
    # HTTP-запрос с ретраями (семафор внутри цикла)
    # ------------------------------------------------------------------

    async def _запрос_async(
        self,
        сессия: aiohttp.ClientSession,
        url: str,
        семафор: asyncio.Semaphore,
        попыток: int = 5,
        задержка: float = 1.5,
    ):
        for попытка in range(1, попыток + 1):
            try:
                async with семафор:
                    async with сессия.get(
                        url, timeout=aiohttp.ClientTimeout(total=20)
                    ) as resp:
                        resp.raise_for_status()
                        return await resp.json(content_type=None)
            except Exception as e:
                if попытка < попыток:
                    print(f'    [попытка {попытка}/{попыток}] {e}')
                    await asyncio.sleep(задержка * попытка)
        return None

    # ------------------------------------------------------------------
    # Cursor → список смещений оставшихся страниц
    # ------------------------------------------------------------------

    @staticmethod
    def _страницы_из_cursor(данные: dict) -> list[int]:
        cursor_data = (данные.get('history.cursor') or {}).get('data') or []
        if not cursor_data:
            return []
        _, всего, размер = cursor_data[0]
        return list(range(размер, всего, размер))

    # ------------------------------------------------------------------
    # Загрузка истории одного фьючерса
    # ------------------------------------------------------------------

    async def _загрузить_историю_фьючерса(
        self,
        сессия: aiohttp.ClientSession,
        семафор: asyncio.Semaphore,
        secid: str,
    ) -> int:
        def _url(старт: int) -> str:
            return (
                f'https://iss.moex.com/iss/history/engines/futures/'
                f'markets/forts/securities/{secid}.json'
                f'?from={self.дата_начала}&till={self.дата_конца}'
                f'&history.columns={КОЛОНКИ_ФЬЮЧЕРСА}&start={старт}'
            )

        данные_0 = await self._запрос_async(сессия, _url(0), семафор)
        if not данные_0:
            return 0

        строки_0 = данные_0['history']['data']
        колонки  = данные_0['history']['columns']
        if not строки_0:
            return 0

        все_строки = list(строки_0)

        смещения = self._страницы_из_cursor(данные_0)
        if not смещения and len(строки_0) >= 100:
            смещения = list(range(100, 1400, 100))

        if смещения:
            результаты = await asyncio.gather(
                *[self._запрос_async(сессия, _url(s), семафор) for s in смещения],
                return_exceptions=True,
            )
            for р in результаты:
                if isinstance(р, Exception) or not р:
                    break
                строки = р['history']['data']
                if not строки:
                    break
                все_строки.extend(строки)
                if len(строки) < 100:
                    break

        idx_date  = колонки.index('TRADEDATE')
        idx_price = колонки.index('SETTLEPRICE')
        n = 0
        for строка in все_строки:
            цена_val = строка[idx_price]
            if цена_val is not None:
                try:
                    цена = float(цена_val)
                    if цена > 0:
                        self._кэш_фьючерсов[(secid, строка[idx_date])] = цена
                        n += 1
                except (ValueError, TypeError):
                    pass
        return n

    # ------------------------------------------------------------------
    # Параллельная предзагрузка всех квартальных контрактов
    # ------------------------------------------------------------------

    async def _предзагрузить_фьючерсы(
        self,
        сессия: aiohttp.ClientSession,
        семафор: asyncio.Semaphore,
    ) -> None:
        год_нач = datetime.strptime(self.дата_начала, '%Y-%m-%d').year
        год_кон = datetime.strptime(self.дата_конца, '%Y-%m-%d').year

        квартальные_коды = ['H', 'M', 'U', 'Z']
        контракты = [
            f'Si{код}{год % 10}'
            for год in range(год_нач, год_кон + 2)
            for код in квартальные_коды
        ]

        print(f'Предзагрузка цен {len(контракты)} контрактов Si...')
        начало = time.time()

        результаты = await asyncio.gather(
            *[self._загрузить_историю_фьючерса(сессия, семафор, c) for c in контракты],
            return_exceptions=True,
        )

        загружено = sum(
            1 for r in результаты
            if not isinstance(r, Exception) and isinstance(r, int) and r > 0
        )
        print(f'  Готово за {time.time() - начало:.1f}с | '
              f'{загружено}/{len(контракты)} контрактов с данными | '
              f'{len(self._кэш_фьючерсов):,} цен в кэше')

    # ------------------------------------------------------------------
    # Загрузка опционов за один день
    # ------------------------------------------------------------------

    async def _опционы_за_день_async(
        self,
        сессия: aiohttp.ClientSession,
        семафор: asyncio.Semaphore,
        дата: str,
    ) -> pd.DataFrame:
        def _url(старт: int) -> str:
            return (
                'https://iss.moex.com/iss/history/engines/futures/'
                f'markets/options/securities.json'
                f'?date={дата}&start={старт}'
            )

        данные_0 = await self._запрос_async(сессия, _url(0), семафор)
        if данные_0 is None:
            return pd.DataFrame()

        строки_0  = данные_0['history']['data']
        колонки_0 = данные_0['history']['columns']

        if not строки_0:
            return pd.DataFrame()

        все_строки = list(строки_0)

        смещения = self._страницы_из_cursor(данные_0)
        if not смещения and len(строки_0) >= 100:
            смещения = list(range(100, 50_001, 100))

        if смещения:
            результаты = await asyncio.gather(
                *[self._запрос_async(сессия, _url(s), семафор) for s in смещения],
                return_exceptions=True,
            )
            for рез in результаты:
                if isinstance(рез, Exception) or рез is None:
                    break
                строки = рез['history']['data']
                if not строки:
                    break
                все_строки.extend(строки)
                if len(строки) < 100:
                    break

        df = pd.DataFrame(все_строки, columns=колонки_0)
        df = df[df['SECID'].str.startswith('Si', na=False)]
        if df.empty:
            return pd.DataFrame()

        цена_col = None
        for col in self._ЦЕНА_КОЛОНКИ:
            if col in df.columns:
                vals = pd.to_numeric(df[col], errors='coerce')
                if (vals > 0).any():
                    цена_col = col
                    break

        if цена_col is None:
            return pd.DataFrame()

        df['SETTLEPRICE'] = pd.to_numeric(df[цена_col], errors='coerce')
        df = df[df['SETTLEPRICE'] > 0]

        if 'TRADEDATE' not in df.columns:
            df['TRADEDATE'] = дата

        return df[['TRADEDATE', 'SECID', 'SETTLEPRICE']].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Обработка одного дня
    # ------------------------------------------------------------------

    async def _обработать_день_async(
        self,
        сессия: aiohttp.ClientSession,
        семафор: asyncio.Semaphore,
        дата: str,
    ) -> pd.DataFrame:
        df = await self._опционы_за_день_async(сессия, семафор, дата)
        if df.empty:
            return pd.DataFrame()

        разобранные = df['SECID'].apply(self._разобрать_secid)
        маска = разобранные.notna()
        df = df[маска].copy()
        разобранные = разобранные[маска]
        if df.empty:
            return pd.DataFrame()

        parsed_df = pd.DataFrame(разобранные.tolist(), index=df.index)
        df = pd.concat([df, parsed_df], axis=1)

        df['S'] = pd.to_numeric(
            df['futures_secid'].map(
                lambda fid: self._кэш_фьючерсов.get((fid, дата))
            ),
            errors='coerce',
        )
        df = df[df['S'].notna() & (df['S'] > 0)]
        if df.empty:
            return pd.DataFrame()

        дата_dt = pd.to_datetime(дата).date()
        df['T'] = df['lastdeldate'].apply(
            lambda d: (d - дата_dt).days / 365.0
        )
        df = df[df['T'] > 1 / 365]
        if df.empty:
            return pd.DataFrame()

        df['TRADEDATE'] = pd.to_datetime(df['TRADEDATE'])
        df['r'] = self._ставка_цб(дата)

        итог = df[[
            'TRADEDATE', 'SECID', 'optiontype',
            'S', 'strike', 'T', 'r', 'SETTLEPRICE',
            'futures_secid', 'lastdeldate',
        ]].copy()
        итог.rename(columns={
            'optiontype':    'OPTIONTYPE',
            'strike':        'K',
            'SETTLEPRICE':   'цена_опциона',
            'futures_secid': 'UNDERLYINGASSET',
            'lastdeldate':   'LASTDELDATE',
        }, inplace=True)

        return итог.reset_index(drop=True)

    # ------------------------------------------------------------------
    # Главный async-метод
    # ------------------------------------------------------------------

    async def _собрать_данные_async(self) -> pd.DataFrame:
        файл_итог = os.path.join(self.папка_данных, 'опционы_si_полный.csv')

        if os.path.exists(файл_итог):
            print(f'Найден готовый датасет: {файл_итог}')
            итог = pd.read_csv(файл_итог)
            итог['TRADEDATE']   = pd.to_datetime(итог['TRADEDATE'])
            итог['LASTDELDATE'] = pd.to_datetime(итог['LASTDELDATE'])
            return итог

        дата = datetime.strptime(self.дата_начала, '%Y-%m-%d')
        дата_конец = datetime.strptime(self.дата_конца, '%Y-%m-%d')
        рабочие_дни: list[str] = []
        while дата <= дата_конец:
            if дата.weekday() < 5:
                рабочие_дни.append(дата.strftime('%Y-%m-%d'))
            дата += timedelta(days=1)

        все: list[pd.DataFrame] = []
        ещё_нужно: list[str] = []
        for дата_стр in рабочие_дни:
            файл_дня = os.path.join(self.папка_данных, f'{дата_стр}.csv')
            if os.path.exists(файл_дня):
                try:
                    df_дня = pd.read_csv(файл_дня)
                    if not df_дня.empty:
                        все.append(df_дня)
                except Exception:
                    pass
            else:
                ещё_нужно.append(дата_стр)

        print(f'Кэш: {len(рабочие_дни) - len(ещё_нужно)} дней. '
              f'Загружаем ещё: {len(ещё_нужно)} дней.')

        if ещё_нужно:
            семафор   = asyncio.Semaphore(self.параллельно)
            коннектор = aiohttp.TCPConnector(limit=self.параллельно * 2)

            async with aiohttp.ClientSession(connector=коннектор) as сессия:
                await self._предзагрузить_фьючерсы(сессия, семафор)

                async def _с_датой(д: str) -> tuple[str, pd.DataFrame]:
                    рез = await self._обработать_день_async(сессия, семафор, д)
                    return д, рез

                задачи = [asyncio.create_task(_с_датой(д)) for д in ещё_нужно]
                завершено = 0

                for coro in asyncio.as_completed(задачи):
                    дата_стр, df_дня = await coro
                    завершено += 1
                    файл_дня = os.path.join(self.папка_данных, f'{дата_стр}.csv')

                    if not df_дня.empty:
                        df_дня.to_csv(файл_дня, index=False)
                        все.append(df_дня)
                    else:
                        pd.DataFrame(columns=ПУСТЫЕ_КОЛОНКИ).to_csv(файл_дня, index=False)

                    if завершено % 100 == 0 or завершено == len(ещё_нужно):
                        print(f'  [{завершено}/{len(ещё_нужно)}] дней обработано')

        if not все:
            print('Данные не собраны.')
            return pd.DataFrame()

        итог = pd.concat(все, ignore_index=True)
        итог['TRADEDATE']   = pd.to_datetime(итог['TRADEDATE'])
        итог['LASTDELDATE'] = pd.to_datetime(итог['LASTDELDATE'])
        итог.to_csv(файл_итог, index=False)

        print(f'\nИтого собрано: {len(итог):,} записей')
        print(f'Период:   {итог["TRADEDATE"].min().date()} — {итог["TRADEDATE"].max().date()}')
        print(f'Call:     {(итог["OPTIONTYPE"] == "C").sum():,}')
        print(f'Put:      {(итог["OPTIONTYPE"] == "P").sum():,}')
        print(f'Сохранено: {файл_итог}')
        return итог

    # ------------------------------------------------------------------
    # Публичный синхронный метод
    # ------------------------------------------------------------------

    def собрать_данные(self) -> pd.DataFrame:
        try:
            asyncio.get_running_loop()
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                return ex.submit(asyncio.run, self._собрать_данные_async()).result()
        except RuntimeError:
            return asyncio.run(self._собрать_данные_async())


if __name__ == '__main__':
    from google.colab import drive
    drive.mount('/drive')

    парсер = ПарсерОпционовSi(
        дата_начала='2022-01-01',
        дата_конца='2026-01-01',
        папка_данных='/drive/MyDrive/data_si',
    )
    df = парсер.собрать_данные()
    if not df.empty:
        print(df.head())
        print(df.dtypes)
    else:
        print('Данные не получены.')
