"""Writes colab/enwik8.ipynb, the notebook of stage 113 for a graphics card: the cell with a memory of 90 MB on the
standard enwik8 test, with a wider network than the processor could teach. The numbers of the processor run in its
first cell are read from the logs.

    python colab/make_enwik8.py        (from research_m5/)
"""
import json
import os

S113 = 'results/stage113'


def result(path):
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if line.startswith('RESULT'):
            p = line.split()
            return float(p[6]), float(p[8]), int(p[4])
    return None


num = lambda v: ('%.4f' % v).replace('.', ',')
main = result(S113 + '/logs/test/enwik8__dm-256.log')
small = result(S113 + '/logs/test/enwik8__from-dm-256-memtrain.log')
equal = result(S113 + '/logs/test/enwik8__dm-256-mem27m.log')
cpu = []
if main:
    cpu.append('| dm-256, память 90 МБ | 0,45 млн | **%s** |' % num(main[1]))
if small:
    cpu.append('| те же веса, память только из 8 МБ | 0,45 млн | %s |' % num(small[1]))
if equal:
    cpu.append('| dm-256, память урезана до 27 млн счётчиков | 0,45 млн | %s |' % num(equal[1]))
cpu_table = '\n'.join(['| что | весов | биты на байт, стандартный тест |', '|---|---|---|'] + cpu) if cpu else \
    '(прогон на процессоре ещё не записан)'
CELL_CPU = main[1] if main else 1.2944

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# enwik8: маленькая сеть с памятью на 90 МБ против опубликованных больших сетей

`research_m5/results/stage113/lm113.py` (этап 113; это `lm.py` этапа 112 с памятью корпуса на 90 МБ).

**Что это.** Языковая модель байтов по порядку Dream Machine: что можно держать точно, держится точно, сеть только
читает. Память корпуса («энциклопедия») — сколько раз какой байт шёл за последними k байтами и за недописанным словом в
обучающем тексте, строится подсчётом без градиента; память статьи — те же счётчики по уже прочитанной части статьи;
стек парных знаков (`<>`, `{{}}`, `[]`) найден в сыром тексте (`laws.py`). Сеть — LSTM по байтам, маленький вентиль
смешивает сеть и памяти. Сеть учится на первых 8 МБ обучающих 90 МБ; память держит все 90 МБ.

**Что посчитано на процессоре** (README, этап 113; пороги названы до прогона, стандартный тест прочитан один раз):

{cpu_table}

Опубликованные числа на том же тесте без динамической оценки: LSTM из 7 слоёв (21 млн весов) — 1,67; Grid LSTM
(17 млн) — 1,47; MI-LSTM (17 млн) — 1,44; HyperLSTM (27 млн) — 1,34; mLSTM (46 млн) — 1,24; Mogrifier LSTM (48 млн) —
1,146; Transformer-XL из 12 слоёв (41 млн) — 1,06, из 24 слоёв (277 млн) — 0,99. Память на 90 МБ — 290 млн
счётчиков: это не «бесплатно», а другой вид памяти — точный и без градиента.

**Вопрос для видеокарты.** Процессор не учит сеть шире 256 за разумное время. Здесь учится ячейка dm-1024 (4,9 млн
весов — в 9 раз меньше, чем у mLSTM) с той же памятью, 6 эпох, веса лучшей по `valid` эпохи. Названо до прогона на
видеокарте:

- **удалось**, если dm-1024 на стандартном тесте тратит меньше 1,24 битов на байт (лучше mLSTM, 46 млн весов);
- **частично**, если от 1,24 до {num(CELL_CPU)} (лучше dm-256 с процессора, но не лучше mLSTM);
- **не удалось**, если {num(CELL_CPU)} или больше (более широкая сеть ничего не даёт).

Рядом для проверки — dm-256 на видеокарте (должна повторить число процессора с точностью до шума). С `MX_TRAIN_MB=32`
сеть учится на первых 32 МБ вместо 8 (папки `enwik8-t32`); это нужно больше памяти, чем у обычной машины Colab
(примерно 25 ГБ — среда High-RAM), и итог по этому варианту называется отдельно, по тем же порогам.

Нужно около 13 ГБ оперативной памяти даже при 8 МБ (память на 90 МБ строится в оперативной памяти): обычной машины
Colab (12,7 ГБ) может не хватить — тогда нужна среда High-RAM. Каждая модель — около 15 минут на постройку памяти и
от получаса на обучение (на видеокарте это не запускалось). Готовые журналы не пересчитываются; `MX_BIG` — папка для
журналов на подключённом диске. `MX_QUICK=1` — несколько минут, маленькая сеть, память только из полумегабайта:
проверить, что всё запускается (вывод не в счёт).
''')
code('''
import os, subprocess, sys
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = bool(os.environ.get('MX_QUICK'))
TRAIN_MB = int(os.environ.get('MX_TRAIN_MB', '8'))
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S113 = M5 + '/results/stage113'
BIG = os.environ.get('MX_BIG', ROOT + '/big113')
os.makedirs(BIG, exist_ok=True)
SUFFIX = '' if TRAIN_MB == 8 else '-t%d' % TRAIN_MB
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('ядер:', os.cpu_count(), '| устройство:', DEVICE, '| сеть учится на первых', TRAIN_MB, 'МБ')
if QUICK:
    print('быстрый режим: маленькая сеть, одна эпоха, память из полумегабайта — вывод не в счёт')
''')
md('''
## Что посчитано на процессоре

Строки `RESULT` журналов этапа 113: на отладке (`enwik8-dev`, «тест» — часть стандартной проверочной пятёрки) и на
стандартном тесте.
''')
code('''
for part in ('dev', 'test'):
    folder = f'{S113}/logs/{part}'
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        for line in open(f'{folder}/{name}', errors='replace'):
            if line.startswith('RESULT'):
                print(part, '|', line.strip())
''')
md('''
## enwik8

Скачивается с сайта автора (Mahoney), `prepare.py` проверяет sha256 и режет по стандартным границам: 90 МБ обучения,
5 МБ проверки, последние 5 МБ — тест; внутри частей документ — статья.
''')
code('''
import urllib.request, zipfile
if not os.path.exists(f'{BIG}/enwik8'):
    urllib.request.urlretrieve('https://mattmahoney.net/dc/enwik8.zip', f'{BIG}/enwik8.zip')
    zipfile.ZipFile(f'{BIG}/enwik8.zip').extract('enwik8', BIG)
subprocess.run([sys.executable, S113 + '/prepare.py', f'{BIG}/enwik8'], check=True,
               env=dict(os.environ, MX_TRAIN_MB=str(TRAIN_MB)))
''')
md('''
## Ячейки

dm-256 (как на процессоре) и dm-1024; 6 эпох, память 90 МБ и при обучении.
''')
code('''
EPOCHS = 1 if QUICK else 6
if QUICK:
    MODELS = [('dm-48', ['--hidden', '48', '--memory', 'train', '--limit', '500000'])]
    CORPUS = f'{S113}/data/enwik8{SUFFIX}-dev'
else:
    MODELS = [('dm-256', ['--hidden', '256']),
              ('dm-1024', ['--hidden', '1024', '--lr', '0.001'])]
    CORPUS = f'{S113}/data/enwik8{SUFFIX}'

def finished(path):
    return os.path.exists(path) and any(l.startswith('RESULT') for l in open(path, errors='replace'))

for label, options in MODELS:
    log = f'{BIG}/enwik8{SUFFIX}__{label}.log'
    if finished(log):
        continue
    command = [sys.executable, S113 + '/lm113.py', '--corpus', CORPUS, '--model', 'dm', '--epochs', str(EPOCHS),
               '--device', DEVICE, '--point', f'{BIG}/enwik8{SUFFIX}__{label}.point'] + options
    with open(log, 'a') as out:
        code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, cwd=M5)
    last = [l for l in open(log, errors='replace') if l.startswith('RESULT')]
    print(last[-1].strip() if last else f'{label}: код {code}, см. {log}', flush=True)
''')
md(f'''
## Итог

По порогам, названным в начале: dm-1024 против 1,24 (mLSTM, 46 млн весов) и против {num(CELL_CPU)} (dm-256 с
процессора).
''')
code(f'''
got = {{}}
for label, _ in MODELS:
    log = f'{{BIG}}/enwik8{{SUFFIX}}__{{label}}.log'
    for line in open(log, errors='replace') if os.path.exists(log) else []:
        if line.startswith('RESULT'):
            p = line.split()
            got[label] = (float(p[6]), float(p[8]), int(p[4]))
for label, (valid, test, weights) in got.items():
    print('%-8s весов %9d  valid %.4f  тест %.4f' % (label, weights, valid, test))
if QUICK:
    print('быстрый режим: итог не в счёт')
elif 'dm-1024' in got:
    t = got['dm-1024'][1]
    print('итог' + (' (сеть учится на %d МБ)' % TRAIN_MB if TRAIN_MB != 8 else '') + ':',
          'удалось' if t < 1.24 else 'частично' if t < {CELL_CPU} else 'не удалось',
          '(dm-1024 %.4f; mLSTM 1,24; dm-256 с процессора {num(CELL_CPU)})' % t)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/enwik8.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/enwik8.ipynb:', len(cells), 'cells')
