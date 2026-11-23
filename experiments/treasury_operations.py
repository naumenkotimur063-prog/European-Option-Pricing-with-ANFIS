from selenium import webdriver
from selenium.webdriver.edge.options import Options
from selenium.webdriver.edge.service import Service
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from webdriver_manager.microsoft import EdgeChromiumDriverManager
from bs4 import BeautifulSoup
import pandas as pd
import matplotlib.pyplot as plt
import time

options = Options()
options.add_argument('--headless')
options.add_argument('--no-sandbox')
options.add_argument('--disable-dev-shm-usage')
options.add_argument('--ignore-certificate-errors')

service = Service(EdgeChromiumDriverManager().install())
driver = webdriver.Edge(service=service, options=options)

base_url = "https://roskazna.gov.ru/finansovye-operacii/operacionnyj-den"

instruments = [
    'Банковские депозиты',
    'Договора РЕПО',
    'Банковские счета',
    'Депозиты с центральным контрагентом'
]

def fetch_day(date_str):
    driver.get(f"{base_url}?date={date_str}")
    try:
        WebDriverWait(driver, 10).until(
            EC.presence_of_element_located((By.TAG_NAME, 'table'))
        )
    except:
        return {}
    soup = BeautifulSoup(driver.page_source, 'html.parser')
    results = {}
    for table in soup.find_all('table'):
        for row in table.find_all('tr'):
            cells = row.find_all(['td', 'th'])
            if len(cells) >= 2:
                name = cells[0].get_text(strip=True)
                for inst in instruments:
                    if inst.lower() in name.lower():
                        try:
                            amount = float(cells[-1].get_text(strip=True)
                                           .replace(' ', '').replace(',', '.'))
                            results[inst] = amount
                        except:
                            pass
    return results

dates = pd.date_range('2026-02-01', '2026-03-31', freq='B')
all_data = []

for d in dates:
    date_str = d.strftime('%d.%m.%Y')
    try:
        day_data = fetch_day(date_str)
        if day_data:
            day_data['date'] = d
            all_data.append(day_data)
            print(f"{date_str}: OK — {day_data}")
        else:
            print(f"{date_str}: данных нет")
    except Exception as e:
        print(f"Ошибка для {date_str}: {e}")
    time.sleep(1)

driver.quit()

if not all_data:
    print("Данные не получены")
else:
    df = pd.DataFrame(all_data).set_index('date')
    df = df[[c for c in instruments if c in df.columns]]

    fig, ax = plt.subplots(figsize=(14, 6))
    df.plot(ax=ax, marker='o')
    ax.set_title('Динамика размещений Федерального Казначейства (фев–март 2026)')
    ax.set_ylabel('млрд руб.')
    ax.set_xlabel('Дата')
    plt.tight_layout()
    plt.savefig('roskazna_dynamics.pdf')
    plt.show()