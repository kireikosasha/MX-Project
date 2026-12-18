"""Writes colab/enwik8_116.ipynb, the notebook of stage 116 for a graphics card: the cell of stage 114 (dm-2048 with
the first and second guesses of the memories, which also go straight into the logits) with a second LSTM of 512 on
top of it that takes a step at every byte (slow116.py --slow 2), 33 epochs, the standard enwik8 test, seed 1 (seed 0
runs on a processor: results/stage116/rotate116h.sh).  The cell follows the valid text of the debugging runs
(results/stage116/logs/dev/decision.txt: the second layer at every byte above the LSTM of words); the numbers of
the processor runs are read from the logs.

    python colab/make_enwik8_116.py        (from research_m5/)
"""
import json
import os

S114, S116 = 'results/stage114', 'results/stage116'


def result(path):
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if line.startswith('RESULT'):
            p = line.split()
            test = p[p.index('test') + 1]
            return float(p[p.index('valid') + 1]), (float(test) if test != '-' else None), int(p[p.index('weights') + 1])
    return None


decision = open(S116 + '/logs/dev/decision.txt').read().strip().splitlines()
assert any(l.startswith('the rate of words does not keep') for l in decision), decision
num = lambda v: ('%.4f' % v).replace('.', ',')
rows = [('dm-2048 со вторыми догадками, 88 МБ трижды (33 эпохи), зерно 0', S114 + '/logs/enwik8__rotate114-second-dm-2048-e33.log'),
        ('dm-2048 со вторыми догадками, 88 МБ трижды (33 эпохи), зерно 1', S114 + '/logs/enwik8__rotate114-second-dm-2048-e33-seed1.log'),
        ('то же + второй слой на 512, 33 эпохи, зерно 0', S116 + '/logs/enwik8__rotate116-bytes-s512-dm-2048-e33.log')]
cpu = []
for what, path in rows:
    r = result(path)
    if r and r[1] is not None:
        cpu.append('| %s | %s млн | %s |' % (what, ('%.2f' % (r[2] / 1e6)).replace('.', ','), num(r[1])))
cpu_table = '\n'.join(['| что | весов | биты на байт, стандартный тест |', '|---|---|---|'] + cpu)
dev = []
for name, what in (('second', 'ячейка этапа 115 (одна LSTM на 256)'), ('words', '+ LSTM на 256, шаг в конце слова'),
                   ('bytes', '+ та же LSTM, шаг на каждом байте'), ('wide', 'одна LSTM на 400 (те же веса)')):
    seeds = [result('%s/logs/dev/enwik8__dev-dm-%d-e11-%s%s.log' % (S116, 400 if name == 'wide' else 256, name, tail))
             for tail in ('', '-seed1')] if name != 'second' else []
    if name == 'second':
        seeds = [result('results/stage115/logs/dev/enwik8__dev-dm-256-e11-second%s.log' % tail) for tail in ('', '-seed1')]
    if all(seeds):
        dev.append('| %s | %s | %s | %s |' % (what, num(seeds[0][0]), num(seeds[1][0]), num((seeds[0][0] + seeds[1][0]) / 2)))
dev_table = '\n'.join(['| dm-256, 11 эпох, `valid` | зерно 0 | зерно 1 | среднее |', '|---|---|---|---|'] + dev)

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# enwik8: ячейка с памятью на 90 МБ и вторым слоем

`research_m5/results/stage116/rotate116.py --slow 2 --size 512` (этап 116).

**Что это.** Ячейка этапа 114 (блокнот `colab/enwik8_114.ipynb`): LSTM по байтам, память корпуса на 90 МБ и память
статьи, посчитанные без градиента, стек парных знаков, вентиль, первые и вторые догадки памятей, которые идут и прямо в
выход сети. Этап 115 показал, где остаются биты: 58 % — в первых двух байтах слова; памяти там больше ничего не дают,
это выбор следующего слова, то есть работа читателя. Этап 116 проверял второй уровень читателя: вторую LSTM поверх
байтовой, её выход прибавляется к состоянию байтовой LSTM (`slow116.py`, начинает с нуля, так что ячейка начинает как
ячейка этапа 114). Было три способа потратить одни и те же веса: вторая LSTM делает шаг только в конце слова
(`words`, «читать словами, как человек»: Schmidhuber, 1992; El Hihi и Bengio, 1995; SpaceByte, 2024), на каждом байте
(`bytes`, обычный второй слой) или вместо неё одна более широкая LSTM (`wide`).

**Выбор на отладке** (dm-256, 11 эпох, два зерна, `results/stage116/logs/dev/decision.txt`):

{dev_table}

По правилу, названному до прогонов, `words` взят против `wide` (−0,45 %), но контроль `bytes` лучше `words` на обоих
зёрнах (в среднем на 0,43 %) и лучше `wide` на 0,88 %. Поэтому долгий прогон перед запуском, только по `valid`,
переведён на второй слой на каждом байте (README, этап 116): выигрыш дала глубина, а не шаг по словам.

**Что посчитано на процессоре** (стандартный тест, тест прочитан по разу):

{cpu_table}

Опубликованные числа на том же тесте без динамической оценки: mLSTM (46 млн весов) — 1,24; Mogrifier LSTM (48 млн) —
1,146; SHA-RNN (54 млн) — 1,068; Transformer-XL из 12 слоёв (41 млн) — 1,06.

**Вопрос для видеокарты.** dm-2048 со вторым слоем на 512 (26,1 млн весов — на 31,7 % больше, чем у dm-2048 без
него), 33 эпохи (88 МБ трижды), `--lr 0.0007`, веса лучшей по `valid` эпохи — то же, что `rotate116h.sh` на процессоре
с зерном 0; здесь зерно 1. Названо до обоих прогонов (порог тот же, что в README для зерна 0):

- **лучше**, если на стандартном тесте меньше 1,1395 бита на байт — на 0,3 % ниже среднего двух зёрен dm-2048 без
  второго слоя (1,1429); те же +32 % весов шириной дали бы порядка 0,2 %;
- иначе — **не лучше**.

Когда посчитаны оба зерна, итог — по их среднему против того же 1,1395.

Памяти нужно около 7 ГБ (обычная машина Colab подходит), диска — около 13 ГБ под счётчики. Подсчёт памяти — один раз;
эпоха — признаки куска (несколько минут на процессоре) и обучение. На видеокарте это не запускалось. `MX_BIG` — папка
на подключённом диске: туда идут счётчики, журнал и место продолжения, так что после обрыва сессии прогон
продолжается с последней эпохи. `MX_QUICK=1` — несколько минут, маленькая сеть, миниатюра enwik8 на 6 МБ: проверить,
что всё запускается (вывод не в счёт).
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
S114, S116 = M5 + '/results/stage114', M5 + '/results/stage116'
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

Строки `RESULT` журналов этапов 114 и 116 и выбор этапа 116.
''')
code('''
for folder in (S114 + '/logs', S116 + '/logs', S116 + '/logs/dev'):
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith('.log'):
            for line in open(f'{folder}/{name}', errors='replace'):
                if line.startswith('RESULT'):
                    print(line.strip())
print(open(S116 + '/logs/dev/decision.txt').read())
''')
md('''
## enwik8 и память корпуса

Скачивается с сайта автора (Mahoney); sha256 проверяется. Стандартные границы: 90 МБ обучения, 5 МБ проверки
(`valid` — первый мегабайт), последние 5 МБ — тест. Память всех 90 МБ и признаки `valid` и теста считаются один раз
(`prepare114.py`); если папка `MX_BIG` осталась от блокнота этапа 114, всё это уже есть.
''')
code('''
import urllib.request, zipfile
if not os.path.exists(f'{BIG}/enwik8'):
    urllib.request.urlretrieve('https://mattmahoney.net/dc/enwik8.zip', f'{BIG}/enwik8.zip')
    zipfile.ZipFile(f'{BIG}/enwik8.zip').extract('enwik8', BIG)
CACHE = f'{BIG}/cache-standard' + ('-quick' if QUICK else '')
if not QUICK:
    subprocess.run([sys.executable, S114 + '/prepare114.py', f'{BIG}/enwik8', CACHE, 'standard'], check=True, cwd=S114)
''')
md('''
## Ячейка

dm-2048 со вторыми догадками и вторым слоем на 512, 33 эпохи (трижды по 11 кускам), `--lr 0.0007`, зерно 1.
Каждая эпоха — отдельный запуск скрипта: веса, оптимизатор и место хранятся в `MX_BIG`.
''')
code('''
if QUICK:
    LABEL, OPTIONS = 'quick', ['--hidden', '48', '--size', '32', '--epochs', '2', '--small', '6', '--piece', '1']
else:
    LABEL, OPTIONS = 'bytes-s512-dm-2048-e33-seed1', ['--hidden', '2048', '--size', '512', '--lr', '0.0007',
                                                      '--epochs', '33', '--seed', '1']
log = f'{BIG}/enwik8__rotate116-{LABEL}.log'
def finished():
    return os.path.exists(log) and any(l.startswith('RESULT') for l in open(log, errors='replace'))
while not finished():
    command = [sys.executable, S116 + '/rotate116.py', '--slow', '2', '--enwik8', f'{BIG}/enwik8',
               '--test', 'standard', '--cache', CACHE, '--device', DEVICE,
               '--point', f'{BIG}/enwik8__rotate116-{LABEL}.point'] + OPTIONS
    with open(log, 'a') as out:
        code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, cwd=S116)
    lines = [l.strip() for l in open(log, errors='replace') if 'valid bits' in l or l.startswith('RESULT')]
    print(lines[-1] if lines else '', flush=True)
    if code:
        print('код', code, '— см.', log)
        break
''')
md('''
## Итог

По порогу, названному в начале: тест меньше 1,1395 — **лучше** (dm-2048 без второго слоя: 1,1438 и 1,1420, среднее 1,1429).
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
        print('зерно 1:', 'лучше' if test < 1.1395 else 'не лучше', '(порог 1,1395; без второго слоя 1,1438 и 1,1420)')
        cpu = S116 + '/logs/enwik8__rotate116-bytes-s512-dm-2048-e33.log'
        for line in open(cpu, errors='replace') if os.path.exists(cpu) else []:
            if line.startswith('RESULT'):
                p = line.split()
                zero = float(p[p.index('test') + 1])
                mean = (zero + test) / 2
                print('зерно 0 на процессоре %.4f, среднее двух зёрен %.4f:' % (zero, mean),
                      'лучше' if mean < 1.1395 else 'не лучше')
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/enwik8_116.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/enwik8_116.ipynb:', len(cells), 'cells;', len(dev), 'rows of the dev table,', len(cpu), 'rows of the processor table')
