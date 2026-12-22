"""Writes colab/enwik8_124.ipynb, the notebook of the encyclopedia for a graphics card: the cell of stage 116 at the size
of the long runs (dm-2048 with a second LSTM of 512 at every byte) with the foreign memory of stage 123 (900 MB of
enwik9 beyond enwik8, counted once without weights, as five more experts), 33 epochs, the standard enwik8 test, seed 0.
The same cell without the foreign memory is the processor run of stage 116 (test 1.1395).  The numbers of the processor
runs (stage 123 on valid, stage 124 on the test) are read from the logs when they are there.

    python colab/make_enwik8_124.py        (from research_m5/)
"""
import json
import os

S116, S123, S124 = 'results/stage116', 'results/stage123', 'results/stage124'


def result(path):
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if line.startswith('RESULT'):
            p = line.split()
            test = p[p.index('test') + 1]
            return float(p[p.index('valid') + 1]), (float(test) if test != '-' else None), int(p[p.index('weights') + 1])
    return None


num = lambda v: ('%.4f' % v).replace('.', ',')
mln = lambda w: ('%.2f' % (w / 1e6)).replace('.', ',')
decision = open(S123 + '/logs/dev/decision.txt').read()
assert 'cell: foreign' in decision, decision
dev = []
for what, path in (('`bytes` этапа 116 (без энциклопедии)', S116 + '/logs/dev/enwik8__dev-dm-256-e11-bytes%s.log'),
                   ('с энциклопедией (этап 123)', S123 + '/logs/dev/enwik8__dev-dm-256-e11-foreign%s.log')):
    seeds = [result(path % tail) for tail in ('', '-seed1')]
    assert all(seeds), path
    dev.append('| %s | %s млн | %s | %s | %s |' % (what, mln(seeds[0][2]), num(seeds[0][0]), num(seeds[1][0]),
                                                  num((seeds[0][0] + seeds[1][0]) / 2)))
dev_table = '\n'.join(['| dm-256, 11 эпох, `valid` | весов | зерно 0 | зерно 1 | среднее |', '|---|---|---|---|---|'] + dev)
cpu = []
for what, path in (('dm-2048 + второй слой на 512, без энциклопедии (этап 116)',
                    S116 + '/logs/enwik8__rotate116-bytes-s512-dm-2048-e33.log'),
                   ('dm-256 + второй слой на 256, без энциклопедии (контроль этапа 124)',
                    S124 + '/logs/enwik8__control124-bytes-s256-dm-256-e33.log'),
                   ('dm-256 + второй слой на 256, с энциклопедией (этап 124)',
                    S124 + '/logs/enwik8__rotate124-foreign-s256-depth2-dm-256-e33.log')):
    r = result(path)
    if r and r[1] is not None:
        cpu.append('| %s | %s млн | %s | %s |' % (what, mln(r[2]), num(r[0]), num(r[1])))
cpu_table = '\n'.join(['| 33 эпохи, зерно 0 | весов | `valid` | тест |', '|---|---|---|---|'] + cpu)

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# enwik8: большая ячейка и энциклопедия

`research_m5/results/stage124/rotate124.py --depth 2 --size 512 --hidden 2048` (этапы 122–124).

**Что это.** Ячейка этапа 116 (блокнот `colab/enwik8_116.ipynb`): LSTM по байтам и вторая LSTM на каждом байте, память
корпуса на 90 МБ и память статьи, посчитанные без градиента, стек парных знаков, вентиль, первые и вторые догадки
памятей. К ней добавлена **энциклопедия**: 900 МБ Википедии из enwik9 после enwik8, которых сеть не видит, сосчитанные
один раз без единого веса, — порядки 8, 12, 16, 24 и 32 байта, пять новых экспертов вентиля (`build123.py`,
`foreign123.py`). Знание лежит в счётчиках, которые не стоят ни одного умножения на шаге; веса тратятся на читателя.

Это вне правил enwik8: по ним модель видит только первые 90 МБ. Числа из статей ниже — ориентир «чего стоит
сосчитанный чужой текст против весов», а не место в таблице.

**Что показала отладка** (dm-256, 11 эпох, два зерна, `results/stage123/logs/dev/decision.txt`):

{dev_table}

Энциклопедия взята в ячейку: −8,27 % по двум зёрнам, без мест дословных копий из чужого текста −7,39 %, и разрыв не
сужается с эпохами. Проба снаружи готовой ячейки (этап 122) давала 2,42 % и росла с текстом: 90 МБ — 0,35 %, 270 —
1,24 %, 900 — 2,42 %.

**Что посчитано на процессоре** (стандартный тест, тест прочитан по разу):

{cpu_table}

Опубликованные числа на том же тесте без динамической оценки: Mogrifier LSTM (48 млн весов) — 1,146; SHA-RNN (54 млн)
— 1,068; Transformer-XL из 12 слоёв (41 млн) — 1,06.

**Вопрос для видеокарты: держится ли выигрыш энциклопедии на большой ячейке.** На глубине он не удержался: второй слой
дал −1,03 % на отладке dm-256 и только −0,30 % на dm-2048. dm-2048 со вторым слоем на 512 и энциклопедией, 33 эпохи
(88 МБ трижды), `--lr 0.0007`, веса лучшей по `valid` эпохи, зерно 0 — то же, что `rotate116h.sh` на процессоре
(тест 1,1395), с энциклопедией. Названо до прогона (README, этап 124):

- **держится**, если на стандартном тесте меньше 1,0924 — на половину выигрыша отладки (8,27 % / 2) ниже 1,1395;
- иначе — **не держится**; рядом печатается, на сколько тест ниже 1,1395 и где он против Transformer-XL (1,06).

Замечание после факта (порог не меняется): маленькая ячейка этапа 124 с энциклопедией уже дала 1,0926. Взятый порог
значит «выигрыш держится»; добавляет ли что-то сама ширина, видно по сравнению с 1,0926 — оно тоже печатается.

Что нужно: около 20 ГБ диска (enwik9 — 1 ГБ, память корпуса — около 13 ГБ, энциклопедия — 4,1 ГБ) и около 12 ГБ
памяти (обычная машина Colab на пределе; лучше «High-RAM»). Счёт энциклопедии — один раз, около часа на четырёх ядрах
(по одному порядку: два сразу не помещаются в 15 ГБ); эпоха — признаки куска (около 5 минут на четырёх ядрах) и
обучение. На видеокарте это не запускалось. `MX_BIG` — папка на подключённом диске: туда идут счётчики, энциклопедия,
журнал и место продолжения, так что после обрыва сессии прогон продолжается с последней эпохи. `MX_QUICK=1` —
маленькая сеть на миниатюре enwik8 и энциклопедия по 45 МБ: проверить, что всё запускается (около получаса из-за
счёта энциклопедии; вывод не в счёт).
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
S114, S116, S123, S124 = (M5 + '/results/stage%d' % n for n in (114, 116, 123, 124))
BIG = os.environ.get('MX_BIG', ROOT + '/big114')
os.makedirs(BIG, exist_ok=True)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('ядер:', os.cpu_count(), '| устройство:', DEVICE)
if QUICK:
    print('быстрый режим: маленькая сеть, две эпохи, миниатюра enwik8, энциклопедия по 45 МБ — вывод не в счёт')
''')
md('''
## Что посчитано на процессоре

Строки `RESULT` журналов этапов 116, 123 и 124 и решения этапов 123 и 124.
''')
code('''
for folder in (S116 + '/logs', S123 + '/logs/dev', S124 + '/logs'):
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        if name.endswith('.log'):
            for line in open(f'{folder}/{name}', errors='replace'):
                if line.startswith('RESULT'):
                    print(line.strip())
for path in (S123 + '/logs/dev/decision.txt', S124 + '/logs/decision.txt'):
    if os.path.exists(path):
        print(open(path).read())
''')
md('''
## enwik8, enwik9 и память корпуса

Оба файла скачиваются с сайта автора (Mahoney); sha256 проверяется, и первые 100 МБ enwik9 должны совпасть с enwik8.
Стандартные границы enwik8: 90 МБ обучения, 5 МБ проверки (`valid` — первый мегабайт), последние 5 МБ — тест. Память
всех 90 МБ и признаки `valid` и теста считаются один раз (`prepare114.py`); если папка `MX_BIG` осталась от блокнотов
этапов 114 или 116, всё это уже есть.
''')
code('''
import hashlib, urllib.request, zipfile
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()
for name, digest in (('enwik8', '2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8'),
                     ('enwik9', '159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc')):
    if not os.path.exists(f'{BIG}/{name}'):
        urllib.request.urlretrieve(f'https://mattmahoney.net/dc/{name}.zip', f'{BIG}/{name}.zip')
        zipfile.ZipFile(f'{BIG}/{name}.zip').extract(name, BIG)
        os.remove(f'{BIG}/{name}.zip')
    assert sha256(f'{BIG}/{name}') == digest, name + ' is not the file of the benchmark'
with open(f'{BIG}/enwik8', 'rb') as a, open(f'{BIG}/enwik9', 'rb') as b:
    assert a.read() == b.read(10 ** 8), 'enwik9 does not begin with enwik8'
print('enwik8 и enwik9 проверены')
CACHE = f'{BIG}/cache-standard' + ('-quick' if QUICK else '')
if not QUICK:
    subprocess.run([sys.executable, S114 + '/prepare114.py', f'{BIG}/enwik8', CACHE, 'standard'], check=True, cwd=S114)
''')
md('''
## Энциклопедия

`build123.py`: для каждого порядка собираются контексты, которые ячейка может спросить (все места enwik8), и по 900 МБ
enwik9 после enwik8 считается, какие байты идут за ними. По одному порядку за раз. Затем места длинных дословных копий
из чужого текста в `valid` и в тесте (`mask123.py`, `mask124.py`: 256 и больше подряд мест, чей контекст из 64 байт есть
в чужом тексте и нет в своих 90 МБ) — чтобы прочитать биты и без них.
''')
code('''
FOREIGN = f'{BIG}/cache-foreign' + ('-quick' if QUICK else '')
for k in (32, 24, 16, 12, 8):
    if not os.path.exists(f'{FOREIGN}/order-{k}.top2.npy'):
        subprocess.run([sys.executable, S123 + '/build123.py', '--enwik8', f'{BIG}/enwik8', '--enwik9', f'{BIG}/enwik9',
                        '--order', str(k), '--out', FOREIGN] + (['--foreign', '45'] if QUICK else []),
                       check=True, cwd=S123)
    print('порядок', k, 'готов', flush=True)
MASKS = []
if not QUICK:
    for script, name, flag in (('mask123.py', 'valid-copies', '--mask'), ('mask124.py', 'test-copies', '--test-mask')):
        if not os.path.exists(f'{BIG}/{name}.npy'):
            folder = S123 if script == 'mask123.py' else S124
            subprocess.run([sys.executable, f'{folder}/{script}', '--enwik8', f'{BIG}/enwik8', '--enwik9', f'{BIG}/enwik9',
                            '--out', f'{BIG}/{name}.npy'], check=True, cwd=folder)
        MASKS += [flag, f'{BIG}/{name}.npy']
''')
md('''
## Ячейка

dm-2048 со вторыми догадками, вторым слоем на 512 и энциклопедией, 33 эпохи (трижды по 11 кускам), `--lr 0.0007`,
зерно 0. Каждая эпоха — отдельный запуск скрипта: веса, оптимизатор и место хранятся в `MX_BIG`.
''')
code('''
if QUICK:
    LABEL, OPTIONS = 'quick', ['--hidden', '48', '--size', '32', '--epochs', '2', '--small', '6', '--piece', '1']
else:
    LABEL, OPTIONS = 'foreign-s512-depth2-dm-2048-e33', ['--hidden', '2048', '--size', '512', '--lr', '0.0007',
                                                         '--epochs', '33', '--seed', '0']
log = f'{BIG}/enwik8__rotate124-{LABEL}.log'
def finished():
    return os.path.exists(log) and any(l.startswith('RESULT') for l in open(log, errors='replace'))
while not finished():
    command = [sys.executable, S124 + '/rotate124.py', '--depth', '2', '--enwik8', f'{BIG}/enwik8',
               '--test', 'standard', '--cache', CACHE, '--foreign', FOREIGN, '--device', DEVICE,
               '--point', f'{BIG}/enwik8__rotate124-{LABEL}.point',
               '--keep', f'{BIG}/enwik8__rotate124-{LABEL}.keep'] + MASKS + OPTIONS
    with open(log, 'a') as out:
        code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, cwd=S124)
    lines = [l.strip() for l in open(log, errors='replace') if 'valid bits' in l or l.startswith('RESULT')]
    print(lines[-1] if lines else '', flush=True)
    if code:
        print('код', code, '— см.', log)
        break
''')
md('''
## Итог

По порогу, названному в начале: тест меньше 1,0924 — выигрыш энциклопедии **держится** на большой ячейке (без неё
1,1395).
''')
code('''
got, clean = None, None
for line in open(log, errors='replace') if os.path.exists(log) else []:
    if line.startswith('RESULT'):
        p = line.split()
        got = (int(p[p.index('weights') + 1]), float(p[p.index('valid') + 1]), float(p[p.index('test') + 1]))
    if line.startswith('test without the long copies'):
        clean = line.strip()
if got:
    weights, valid, test = got
    print('весов %d  valid %.4f  тест %.4f' % got)
    if clean:
        print(clean)
    if QUICK:
        print('быстрый режим: итог не в счёт')
    else:
        print('держится' if test < 1.0924 else 'не держится', '(порог 1,0924; без энциклопедии 1,1395)')
        print('к 1,1395: %+.2f %%; к Transformer-XL из 12 слоёв (1,06): %+.2f %%' % (
            100 * (test / 1.1395 - 1), 100 * (test / 1.06 - 1)))
        print('к маленькой ячейке с энциклопедией (dm-256, этап 124, 1,0926): %+.2f %%' % (100 * (test / 1.0926 - 1)))
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/enwik8_124.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/enwik8_124.ipynb:', len(cells), 'cells;', len(dev), 'rows of the dev table,', len(cpu), 'rows of the processor table')
