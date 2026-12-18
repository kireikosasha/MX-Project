"""Writes colab/enwik8_114.ipynb, the notebook of stage 114 for a graphics card: the cell with a memory of 90 MB
counted once, a network of 2048 that goes over the 88 MB of the training pieces three times, on the standard enwik8
test, with a third seed (--seed 2; seeds 0 and 1 were run on a processor).  The cell follows the choices made on the valid text before the test was read
(results/stage114/logs/dev/decision.txt, then the last line "cell: --guesses N" of decision-b.txt,
decision-c.txt and decision-d.txt where they exist); the numbers of the processor runs are read from the logs.

    python colab/make_enwik8_114.py        (from research_m5/)
"""
import json
import os

S113, S114 = 'results/stage113', 'results/stage114'


def result(path):
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if line.startswith('RESULT'):
            p = line.split()
            test = p[p.index('test') + 1]
            return float(p[p.index('valid') + 1]), (float(test) if test != '-' else None), int(p[p.index('weights') + 1])
    return None


decision = open(S114 + '/logs/dev/decision.txt').read().strip()
GUESSES = 1 if decision.endswith('take') else 0
assert decision.endswith('take') or decision.endswith('leave'), decision
chain = ['`decision.txt`: «%s»' % decision]
for name in ('decision-b.txt', 'decision-c.txt', 'decision-d.txt'):
    path = S114 + '/logs/dev/' + name
    if os.path.exists(path):
        last = open(path).read().strip().splitlines()[-1]
        assert last.startswith('cell: --guesses '), last
        GUESSES = int(last.split()[2])
        chain.append('`%s`: «%s»' % (name, last))
CELL_TEXT = {0: 'без догадок памятей', 1: 'с догадками памятей',
             3: 'с догадками памятей, которые идут и прямо в выход сети',
             5: 'с первыми и вторыми догадками памятей, которые идут и прямо в выход сети'}
num = lambda v: ('%.4f' % v).replace('.', ',')
rows = [('dm-256, сеть учится на 8 МБ шесть раз', S113 + '/logs/test/enwik8__dm-256.log'),
        ('dm-256, 6 кусков (48 МБ)', S113 + '/logs/rotate/enwik8__rotate-dm-256.log'),
        ('dm-1024, 6 кусков (48 МБ)', S113 + '/logs/rotate/enwik8__rotate-dm-1024.log'),
        ('dm-256, 11 кусков (88 МБ)', S113 + '/logs/rotate/enwik8__rotate11-dm-256.log'),
        ('dm-1024, 11 кусков (88 МБ)', S113 + '/logs/rotate/enwik8__rotate11-dm-1024.log'),
        ('dm-1024 с догадками, 11 кусков (88 МБ)', S114 + '/logs/enwik8__rotate114-guesses-dm-1024-e11.log'),
        ('dm-256, 88 МБ трижды (33 эпохи)', S114 + '/logs/enwik8__rotate114-dm-256-e33.log'),
        ('dm-256 с догадками, 88 МБ трижды (33 эпохи)', S114 + '/logs/enwik8__rotate114-guesses-dm-256-e33.log'),
        ('dm-1024 с догадками, 88 МБ трижды (33 эпохи)', S114 + '/logs/enwik8__rotate114-guesses-dm-1024-e33.log'),
        ('dm-2048 с догадками, 11 кусков (88 МБ)', S114 + '/logs/enwik8__rotate114-guesses-dm-2048-e11.log'),
        ('dm-2048 со вторыми догадками, 88 МБ трижды (33 эпохи), зерно 0', S114 + '/logs/enwik8__rotate114-second-dm-2048-e33.log'),
        ('dm-2048 со вторыми догадками, 88 МБ трижды (33 эпохи), зерно 1', S114 + '/logs/enwik8__rotate114-second-dm-2048-e33-seed1.log')]
cpu = []
for what, path in rows:
    r = result(path)
    if r and r[1] is not None:
        cpu.append('| %s | %s млн | %s |' % (what, ('%.2f' % (r[2] / 1e6)).replace('.', ','), num(r[1])))
cpu_table = '\n'.join(['| что | весов | биты на байт, стандартный тест |', '|---|---|---|'] + cpu)
with_text = CELL_TEXT[GUESSES]

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# enwik8: ячейка с памятью на 90 МБ, сеть 2048 читает обучающий текст трижды

`research_m5/results/stage114/rotate114t.py` (этап 114).

**Что это.** Языковая модель байтов по порядку Dream Machine: что можно держать точно, держится точно, сеть только
читает. Память корпуса («энциклопедия») — сколько раз какой байт шёл за последними k байтами и за недописанным словом во
всех 90 МБ обучающего текста; считается один раз, подсчётом, без градиента (`cache114.py`). Память статьи — те же
счётчики по уже прочитанной части статьи; стек парных знаков (`<>`, `{{}}`, `[]`) найден в сыром тексте (`laws.py`).
Сеть — LSTM по байтам, маленький вентиль смешивает сеть и памяти. Сеть учится кусками по 8 МБ: в эпохе e — кусок
e mod 11, а статья куска смотрит в память всех 90 МБ без своей половины куска. По правилу, названному до чтения теста,
ячейка здесь — **{with_text}** (`results/stage114/logs/dev/`: {'; '.join(chain)}). Догадка памяти — самый частый
байт после контекста (память корпуса) или байт после прошлого такого же места (память статьи); «прямо в выход» —
каждая догадка ещё прибавляется с выученным весом к логиту своего байта (`ahead114.py`, `second114.py`). Ячейка
выбиралась только по `valid` на отладке dm-256 и после того, как вопрос и пороги ниже были названы; пороги не менялись.

**Что посчитано на процессоре** (README, этапы 113–114; пороги названы до прогонов, тест прочитан по разу):

{cpu_table}

Опубликованные числа на том же тесте без динамической оценки: LSTM из 7 слоёв (21 млн весов) — 1,67; HyperLSTM
(27 млн) — 1,34; mLSTM (46 млн) — 1,24; Mogrifier LSTM (48 млн) — 1,146; Transformer-XL из 12 слоёв (41 млн) — 1,06,
из 24 слоёв (277 млн) — 0,99. Память на 90 МБ — 290 млн счётчиков: не «бесплатно», а другой вид памяти — точный и без
градиента.

**Вопрос для видеокарты.** Этот вопрос с зерном 0 уже посчитан на процессоре: dm-2048 ({with_text}; 19,8 млн весов —
в 2,4 раза меньше, чем у Mogrifier LSTM), 33 эпохи, веса лучшей по `valid` эпохи, `--lr 0.0007` — **1,1438**, по порогу
«удалось»; повтор с зерном 1 — **1,1420** (среднее двух зёрен 1,1429, на 0,27 % лучше Mogrifier LSTM; на отладке
разные зёрна одной ячейки расходились до 0,9 %). Здесь — то же самое с третьим зерном (`--seed 2`). Скорость обучения — у
ширины 256 было 0,002, у 1024 — 0,001; для 2048 продолжено то же правило (вчетверо шире — вдвое меньше), не
подбиралось. Названо до прогона на видеокарте (пороги те же, что для зерна 0):

- **удалось**, если на стандартном тесте меньше 1,146 бита на байт (лучше Mogrifier LSTM, 48 млн весов, — лучшей
  опубликованной рекуррентной сети);
- **частично** — от 1,146 до 1,1781 (лучше dm-1024 с догадками);
- **не удалось** — 1,1781 или больше.

Памяти нужно около 7 ГБ (обычная машина Colab подходит), диска — около 13 ГБ под счётчики. Подсчёт памяти — один раз
(на 4 ядрах процессора около 10 минут); эпоха — признаки куска (несколько минут на процессоре) и обучение. На видеокарте это
не запускалось. `MX_BIG` — папка на подключённом диске: туда идут счётчики, журнал и место продолжения, так что после
обрыва сессии прогон продолжается с последней эпохи. `MX_QUICK=1` — несколько минут, маленькая сеть, миниатюра
enwik8 на 6 МБ: проверить, что всё запускается (вывод не в счёт).
''')
code('''
import os, subprocess, sys
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = bool(os.environ.get('MX_QUICK'))
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S113, S114 = M5 + '/results/stage113', M5 + '/results/stage114'
BIG = os.environ.get('MX_BIG', ROOT + '/big114')
os.makedirs(BIG, exist_ok=True)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('ядер:', os.cpu_count(), '| устройство:', DEVICE)
if QUICK:
    print('быстрый режим: маленькая сеть, две эпохи, миниатюра enwik8 — вывод не в счёт')
''')
md('''
## Что посчитано на процессоре

Строки `RESULT` журналов этапов 113 и 114.
''')
code('''
for folder in (S113 + '/logs/test', S113 + '/logs/rotate', S114 + '/logs', S114 + '/logs/dev'):
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith('.log'):
            for line in open(f'{folder}/{name}', errors='replace'):
                if line.startswith('RESULT'):
                    print(line.strip())
''')
md('''
## enwik8 и память корпуса

Скачивается с сайта автора (Mahoney); sha256 проверяется. Стандартные границы: 90 МБ обучения, 5 МБ проверки
(`valid` — первый мегабайт), последние 5 МБ — тест. Память всех 90 МБ и признаки `valid` и теста считаются один раз
(`prepare114.py`).
''')
code(f'''
import urllib.request, zipfile
if not os.path.exists(f'{{BIG}}/enwik8'):
    urllib.request.urlretrieve('https://mattmahoney.net/dc/enwik8.zip', f'{{BIG}}/enwik8.zip')
    zipfile.ZipFile(f'{{BIG}}/enwik8.zip').extract('enwik8', BIG)
CACHE = f'{{BIG}}/cache-standard' + ('-quick' if QUICK else '')
if not QUICK:
    subprocess.run([sys.executable, S114 + '/prepare114.py', f'{{BIG}}/enwik8', CACHE, 'standard'], check=True, cwd=S114)
''')
md(f'''
## Ячейка

dm-2048 {with_text}, 33 эпохи (трижды по 11 кускам), `--lr 0.0007`. Каждая эпоха — отдельный запуск скрипта: веса,
оптимизатор и место хранятся в `MX_BIG`.
''')
code(f'''
GUESSES = {GUESSES}
if QUICK:
    LABEL, OPTIONS = 'quick', ['--hidden', '48', '--epochs', '2', '--small', '6', '--piece', '1']
else:
    LABEL, OPTIONS = 'dm-2048-e33-seed2', ['--hidden', '2048', '--lr', '0.0007', '--epochs', '33', '--seed', '2']
log = f'{{BIG}}/enwik8__rotate114-{{LABEL}}.log'
def finished():
    return os.path.exists(log) and any(l.startswith('RESULT') for l in open(log, errors='replace'))
while not finished():
    command = [sys.executable, S114 + '/rotate114t.py', '--guesses', str(GUESSES), '--enwik8', f'{{BIG}}/enwik8',
               '--test', 'standard', '--cache', CACHE, '--device', DEVICE,
               '--point', f'{{BIG}}/enwik8__rotate114-{{LABEL}}.point'] + OPTIONS
    with open(log, 'a') as out:
        code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, cwd=S114)
    lines = [l.strip() for l in open(log, errors='replace') if 'valid bits' in l or l.startswith('RESULT')]
    print(lines[-1] if lines else '', flush=True)
    if code:
        print('код', code, '— см.', log)
        break
''')
md('''
## Итог

По порогам, названным в начале: dm-2048 с зерном 2 против 1,146 (Mogrifier LSTM, 48 млн весов) и 1,1781 (dm-1024 с
догадками); зёрна 0 и 1 на процессоре — 1,1438 и 1,1420.
''')
code('''
got = None
for line in open(log, errors='replace') if os.path.exists(log) else []:
    if line.startswith('RESULT'):
        p = line.split()
        got = (int(p[p.index('weights') + 1]), float(p[p.index('valid') + 1]), float(p[p.index('test') + 1]))
if got:
    weights, valid, test = got
    print('весов %d  valid %.4f  тест %.4f' % got)
    if QUICK:
        print('быстрый режим: итог не в счёт')
    else:
        print('итог:', 'удалось' if test < 1.146 else 'частично' if test < 1.1781 else 'не удалось',
              '(Mogrifier LSTM 1,146; dm-1024 с догадками 1,1781; зёрна 0 и 1 на процессоре 1,1438 и 1,1420)')
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/enwik8_114.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/enwik8_114.ipynb:', len(cells), 'cells; guesses', GUESSES)
