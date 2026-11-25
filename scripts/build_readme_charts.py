"""Build documentation figures from coursework tables, without training a model.

Run from any directory: python scripts/build_readme_charts.py
Source: docs/coursework.tex. Illustrations are explicitly labelled.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'assets'
OUT.mkdir(parents=True, exist_ok=True)
BG, PANEL, TEXT, MUTED = '#0c1424', '#121e33', '#e5edf8', '#9baec8'
TEAL, GOLD, BLUE = '#52dac0', '#ffcb77', '#83aaff'
plt.rcParams.update({'figure.facecolor': BG, 'axes.facecolor': PANEL,
    'axes.edgecolor': PANEL, 'text.color': TEXT, 'axes.labelcolor': MUTED,
    'xtick.color': MUTED, 'ytick.color': MUTED, 'font.family': 'DejaVu Sans',
    'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
with (ROOT / 'results/coursework_metrics.csv').open(encoding='utf-8') as f:
    rows = list(csv.DictReader(f))

def canvas(title, subtitle, cols=1):
    fig, ax = plt.subplots(1, cols, figsize=(13, 5.8), squeeze=False)
    fig.subplots_adjust(top=.75, bottom=.19, left=.09, right=.96, wspace=.3)
    fig.text(.065, .92, title, fontsize=23, weight='bold')
    fig.text(.065, .85, subtitle, fontsize=11, color=MUTED)
    return fig, ax[0]

def save(fig, name, note):
    fig.text(.065, .055, note, fontsize=10, color=MUTED)
    fig.savefig(OUT / name, dpi=160, facecolor=BG)
    plt.close(fig)

fig, axes = canvas('ANFIS · точность оценки опционов',
    'Тестовая выборка курсовой · Si / USD–RUB · меньше ошибка — лучше', 2)
for ax, field, title in zip(axes, ['mae_points', 'rmse_points'], ['MAE, пункты', 'RMSE, пункты']):
    vals = [float(r[field]) for r in rows[:2]]
    bars = ax.bar(['Black–Scholes', 'ANFIS'], vals, color=[BLUE, TEAL], width=.5)
    ax.bar_label(bars, fmt='%.0f', padding=8, color=TEXT, fontsize=16)
    ax.set_ylim(0, max(vals)*1.25)
    ax.set_title(title, loc='left', pad=15)
save(fig, 'pricing_errors.png', 'Источник: docs/coursework.tex. Опубликованные результаты; новое обучение не выполнялось.')

fig, axes = canvas('Два дополнительных взгляда на качество',
    'Метрики имеют разный смысл и показаны на отдельных шкалах', 2)
for ax, field, title, fmt in zip(axes, ['mape_pct', 'r2'],
        ['MAPE, % · меньше лучше', 'R² · больше лучше'], ['%.1f', '%.3f']):
    vals = [float(r[field]) for r in rows[:2]]
    bars = ax.bar(['Black–Scholes', 'ANFIS'], vals, color=[BLUE, TEAL], width=.5)
    ax.bar_label(bars, fmt=fmt, padding=8, color=TEXT, fontsize=16)
    ax.set_ylim(0, 1 if field == 'r2' else 240)
    ax.set_title(title, loc='left', pad=15)
save(fig, 'quality_metrics.png', 'Высокая MAPE требует внимания к дешёвым опционам. R² не является доходностью стратегии.')

fig, axes = canvas('Результаты ANFIS по разделам выборки',
    'Таблица курсовой · состав и ценовой масштаб разделов могут различаться', 2)
splitrows = [rows[2], rows[3], rows[1]]
for ax, field, title in zip(axes, ['mae_points', 'r2'], ['MAE, пункты', 'R²']):
    vals = [float(r[field]) for r in splitrows]
    bars = ax.bar(['Train', 'Validation', 'Test'], vals, color=[BLUE, GOLD, TEAL], width=.55)
    ax.bar_label(bars, fmt='%.3f' if field == 'r2' else '%.0f', padding=8, color=TEXT)
    ax.set_ylim(0, 1.15 if field == 'r2' else 800)
    ax.set_title(title, loc='left', pad=15)
save(fig, 'split_metrics.png', 'Это разные выборки, а не кривая обучения. Снижение MAE само по себе не доказывает улучшение обобщения.')

fig, axes = canvas('Как ANFIS описывает один признак',
    'Иллюстрация начальных Gaussian MF из src/anfis_model.py · не обученные функции', 2)
x = np.linspace(0, 1, 400)
for ax, n in zip(axes, [2, 3]):
    for i, c in enumerate(np.linspace(.1, .9, n)):
        ax.plot(x, np.exp(-.5*((x-c)/(1/n))**2), color=[TEAL, GOLD, BLUE][i], lw=3, label=f'MF {i+1}')
    ax.set_title(f'{n} функции на вход', loc='left', pad=15)
    ax.set_xlabel('Нормализованное значение признака')
    ax.set_ylabel('Степень принадлежности')
    ax.legend(frameon=False, labelcolor=TEXT, fontsize=10)
save(fig, 'membership_functions.png', 'Центры: linspace(0.1, 0.9, n); σ = 1/n. При обучении параметры меняются.')

fig, (ax,) = canvas('Количество правил растёт экспоненциально',
    '6 признаков · полное декартово произведение · число правил = m⁶')
bars = ax.barh(['2 MF · курсовая', '3 MF · текущий main.py', '4 MF · иллюстрация'],
              [64, 729, 4096], color=[TEAL, GOLD, BLUE], height=.5)
ax.bar_label(bars, labels=['64', '729', '4 096'], padding=10, color=TEXT, fontsize=15)
ax.set_xlim(0, 4800)
ax.invert_yaxis()
ax.set_xlabel('Количество правил; это не измерение времени или потребления памяти')
fig.subplots_adjust(left=.28)
save(fig, 'rule_growth.png', 'Текущая конфигурация и эксперимент курсовой различаются. Больше правил не означает выше точность.')

(OUT / 'hero.svg').write_text('''<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="380" viewBox="0 0 1400 380">
<defs><linearGradient id="bg"><stop stop-color="#0c1424"/><stop offset="1" stop-color="#18314a"/></linearGradient></defs>
<rect width="1400" height="380" rx="24" fill="url(#bg)"/>
<g fill="none" stroke="#52dac0" stroke-width="3" opacity=".45">
<path d="M870 290 Q970 -90 1070 290 M970 290 Q1070 -90 1170 290 M1070 290 Q1170 -90 1270 290"/>
<path d="M840 290H1330" stroke="#9baec8" stroke-width="1"/></g>
<g font-family="DejaVu Sans,Arial,sans-serif">
<text x="66" y="76" fill="#52dac0" font-size="18" letter-spacing="4">QUANTITATIVE RESEARCH / MOEX</text>
<text x="62" y="159" fill="#e5edf8" font-size="60" font-weight="bold">Option Pricing</text>
<text x="66" y="211" fill="#e5edf8" font-size="29">ANFIS · нейро-нечёткая модель цены</text>
<text x="66" y="258" fill="#9baec8" font-size="20">Si / USD–RUB · PyTorch · MOEX ISS</text>
<text x="66" y="330" fill="#ffcb77" font-size="19">6 признаков   /   64 правила в курсовой   /   740 948 наблюдений</text>
</g></svg>''', encoding='utf-8')
print(f'Built 5 PNG charts and hero.svg in {OUT}')
