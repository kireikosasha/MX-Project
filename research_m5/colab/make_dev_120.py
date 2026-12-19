"""Writes colab/dev_120.ipynb, the notebook of stage 120 for a graphics card: is the depth of the reader in its
weights or in its reading?  Three cells of deep120.py on dm-256, 11 epochs, seeds 0 and 1, valid only: the cell of
stage 116 (--depth 2), a third LSTM with its own weights (--depth 3) and the second LSTM read twice over each byte
(--depth 3 --share).  All three run on the card, so the rule of README (decide120.py) compares runs of one device;
the processor runs (results/stage120/dev120.sh, queued after the long run of stage 116) are printed when present.

    python colab/make_dev_120.py        (from research_m5/)
"""
import json
import os

S116, S120 = 'results/stage116', 'results/stage120'


def result(path):
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if line.startswith('RESULT'):
            p = line.split()
            return float(p[p.index('valid') + 1]), int(p[p.index('weights') + 1])
    return None


num = lambda v: ('%.4f' % v).replace('.', ',')
dev = []
for name, what in (('bytes', 'байтовый LSTM + второй слой на каждом байте (этап 116)'),):
    seeds = [result('%s/logs/dev/enwik8__dev-dm-256-e11-%s%s.log' % (S116, name, t)) for t in ('', '-seed1')]
    if all(seeds):
        dev.append('| %s | %s | %s | %s |' % (what, num(seeds[0][0]), num(seeds[1][0]), num((seeds[0][0] + seeds[1][0]) / 2)))
dev_table = '\n'.join(['| dm-256, 11 эпох, `valid`, процессор | зерно 0 | зерно 1 | среднее |', '|---|---|---|---|'] + dev)

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# Глубина читателя: веса или чтение?

`research_m5/results/stage120/rotate120.py` (этап 120), отладка на видеокарте.

**Что это.** Ячейка этапа 116: LSTM по байтам с памятью корпуса на 90 МБ и памятью статьи, посчитанными без градиента,
стек парных знаков, вентиль, первые и вторые догадки памятей; поверх байтового LSTM — второй слой LSTM на каждом байте
(h1 = h + W1·s1). Что уже известно на отладке dm-256 (два зерна, README):

- второй слой — −1,03 %, та же прибавка весов шириной — −0,15 %;
- восемь экспертов против одного (те же вычисления, в восемь раз больше весов) — −0,30 %, блок за свой счёт — +0,08 %.

Работает не число весов, а глубина. Но второй слой приносит и то и другое: новые веса и второй проход чтения над
каждым байтом. Если работает проход, глубину можно получать без весов: те же веса читают байт ещё раз. Человек не держит
отдельную сеть на каждый шаг обдумывания, он думает ещё раз тем же мозгом. Старые формы — общие веса у слоёв Universal
Transformer (Dehghani и др., 2018) и ALBERT (Lan и др., 2019), шаги обдумывания у Graves (2016).

| ячейка | что | весов | проходов LSTM на байт |
|---|---|---|---|
| `bytes` | `--depth 2`: ячейка этапа 116 | 1 306 706 | 2 |
| `deep` | `--depth 3`: + третий LSTM на 256 со своими весами (W2 в начале нули) | 1 898 834 | 3 |
| `twice` | `--depth 3 --share`: третий проход — тот же второй LSTM и тот же W1, со своим состоянием | 1 306 706 | 3 |

**Названо до прогонов** (README, этап 120; `results/stage120/decide120.py`): `deep` и `twice` **берутся** каждый, если
их среднее `valid` по двум зёрнам ниже, чем у `bytes`, на 0,3 % или больше. Если берутся оба, ячейкой становится
`twice`, если она не хуже `deep` больше чем на 0,3 %: то же чтение на 592 128 весов меньше. Здесь все три ячейки
считаются на видеокарте, так что правило сравнивает прогоны одного устройства. На процессоре та же отладка стоит в
очереди после долгого прогона этапа 116; что уже посчитано там:

{dev_table}

Как читать итог: `twice` близко к `deep` — глубина в чтении, и следующий шаг — больше проходов тех же весов и проходы
только там, где трудно (первый байт слова — 41 % битов); `deep` берётся, а `twice` нет — глубина в весах; не берётся
ни одна — два слоя на этом размере уже предел глубины.

Шесть прогонов по 11 эпох; эпоха — признаки куска (несколько минут на процессоре) и обучение. На видеокарте это не
запускалось. Памяти нужно около 7 ГБ, диска — около 13 ГБ под счётчики (одни и те же для всех блокнотов enwik8 этапов
114–120). `MX_BIG` — папка на подключённом диске: туда идут счётчики, журналы и места продолжения, так что после обрыва
сессии отладка продолжается с последней эпохи. `MX_QUICK=1` — несколько минут, маленькие сети, миниатюра enwik8 на 6 МБ:
проверить, что всё запускается (вывод не в счёт).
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
S114, S116, S120 = M5 + '/results/stage114', M5 + '/results/stage116', M5 + '/results/stage120'
BIG = os.environ.get('MX_BIG', ROOT + '/big114')
os.makedirs(BIG + '/dev120', exist_ok=True)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('ядер:', os.cpu_count(), '| устройство:', DEVICE)
if QUICK:
    print('быстрый режим: маленькие сети, две эпохи, миниатюра enwik8 — вывод не в счёт')
''')
md('''
## enwik8 и память корпуса

Скачивается с сайта автора (Mahoney); sha256 проверяется. Стандартные границы: 90 МБ обучения, `valid` — первый мегабайт
после них. Память всех 90 МБ и признаки `valid` считаются один раз (`prepare114.py`); если папка `MX_BIG` осталась от
блокнотов этапов 114 или 116, всё это уже есть.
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
## Шесть прогонов

`bytes`, `deep`, `twice` — зерно 0, затем зерно 1. Каждая эпоха — отдельный запуск скрипта: веса, оптимизатор и место
хранятся в `MX_BIG/dev120`.
''')
code('''
ARMS = {'bytes': ['--depth', '2'], 'deep': ['--depth', '3'], 'twice': ['--depth', '3', '--share']}
if QUICK:
    SIZE, SEEDS = ['--hidden', '48', '--size', '32', '--epochs', '2', '--small', '6', '--piece', '1'], [0]
else:
    SIZE, SEEDS = ['--hidden', '256', '--size', '256', '--epochs', '11'], [0, 1]
def log_of(arm, seed):
    return f'{BIG}/dev120/enwik8__dev-dm-256-e11-{arm}' + ('-quick' if QUICK else '') + ('' if seed == 0 else f'-seed{seed}') + '.log'
def valid_of(arm, seed):
    path = log_of(arm, seed)
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if line.startswith('RESULT'):
            return float(line.split(' valid ')[1].split()[0])
    return None
for seed in SEEDS:
    for arm, options in ARMS.items():
        log = log_of(arm, seed)
        while valid_of(arm, seed) is None:
            command = [sys.executable, S120 + '/rotate120.py'] + options + SIZE + [
                '--seed', str(seed), '--no-test', '--enwik8', f'{BIG}/enwik8', '--test', 'standard', '--cache', CACHE,
                '--device', DEVICE, '--point', log[:-4] + '.point']
            with open(log, 'a') as out:
                code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, cwd=S120)
            lines = [l.strip() for l in open(log, errors='replace') if 'valid bits' in l or l.startswith('RESULT')]
            print(arm, 'зерно', seed, '|', lines[-1] if lines else '', flush=True)
            if code:
                raise SystemExit('код %d — см. %s' % (code, log))
''')
md('''
## Итог

Правило, названное в начале (то же, что `decide120.py`), на прогонах этой видеокарты; ниже — та же отладка на
процессоре, если она уже посчитана.
''')
code('''
got = {arm: [valid_of(arm, s) for s in SEEDS] for arm in ARMS}
mean = {arm: sum(v) / len(v) for arm, v in got.items() if None not in v}
for arm, v in got.items():
    print('%-6s' % arm, '  '.join('зерно %d %s' % (s, '-' if x is None else '%.4f' % x) for s, x in zip(SEEDS, v)),
          ' среднее %s' % ('%.4f' % mean[arm] if arm in mean else '-'))
if len(mean) == 3:
    base, deep, twice = mean['bytes'], mean['deep'], mean['twice']
    print('deep против bytes %+.2f %%, twice против bytes %+.2f %%, twice против deep %+.2f %%' % (
        100 * (deep / base - 1), 100 * (twice / base - 1), 100 * (twice / deep - 1)))
    take_deep, take_twice = deep <= 0.997 * base, twice <= 0.997 * base
    if take_deep and take_twice:
        cell = 'twice' if twice <= 1.003 * deep else 'deep'
    else:
        cell = 'deep' if take_deep else 'twice' if take_twice else 'bytes'
    print('ячейка:', cell, '(быстрый режим: не в счёт)' if QUICK else '')
cpu = S120 + '/logs/dev/decision.txt'
print(open(cpu).read() if os.path.exists(cpu) else 'на процессоре отладка этапа 120 ещё не посчитана')
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/dev_120.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/dev_120.ipynb:', len(cells), 'cells;', len(dev), 'rows of the processor table')
