"""Writes colab/text.ipynb, the notebook of stage 112 for a graphics card: the cell with the exact memory against
rivals that are many times larger, on the same real text. The numbers of the processor run in its first cell are
read from the logs.

    python colab/make_text.py        (from research_m5/)
"""
import importlib.util, json


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

t112 = load('results/stage112/tally.py', 't112')
bits, weights, closing, swaps = t112.read('test')
corpora = [c for c in ('py', 'c', 'en', 'wiki', 'ru') if (c, 'dm-256') in bits]
models = [m for m in t112.ORDER if all((c, m) in bits for c in corpora)]
NAMES = {'py': 'Python (библиотека CPython)', 'c': 'C (исходники CPython)', 'en': 'английская проза',
         'wiki': 'английская Википедия (enwik8)', 'ru': 'русская проза'}
LABELS = {'dm-256': 'ячейка dm-256', 'dm-64': 'ячейка dm-64', 'dm-256-mem2.9m': 'dm-256, память 2,9 млн',
          'lstm-256': 'LSTM-256', 'lstm-512': 'LSTM-512',
          'transformer-128x2': 'трансформер 128×2', 'transformer-256x4': 'трансформер 256×4'}
num = lambda v: ('%.3f' % v).replace('.', ',')
thousands = lambda n: ('%d тыс.' % round(n / 1000)) if n < 1e6 else ('%.1f млн' % (n / 1e6)).replace('.', ',')
table = '| корпус | ' + ' | '.join('%s (%s весов)' % (LABELS[m], thousands(weights[m])) for m in models) + ' |\n'
table += '|---|' + '---|' * len(models) + '\n'
for c in corpora:
    table += '| %s | ' % NAMES[c] + ' | '.join(num(bits[(c, m)][1]) for m in models) + ' |\n'
table += '| **среднее** | ' + ' | '.join(
    '**%s**' % num(sum(bits[(c, m)][1] for c in corpora) / len(corpora)) for m in models) + ' |\n'
far = {}
for (c, m), rows in closing.items():
    n = sum(r[1] for r in rows[-2:])
    if n:
        far[(c, m)] = (100.0 * sum(r[2] for r in rows[-2:]) / n, n)
far_text = '; '.join('%s — %s' % (NAMES[c].split(' (')[0], ', '.join(
    '%s %s %%' % (LABELS[m], ('%.1f' % far[(c, m)][0]).replace('.', ',')) for m in models if (c, m) in far))
    for c in ('py', 'c') if (c, 'dm-256') in far)

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# Настоящий текст: маленькая сеть с точной памятью против больших сетей

`research_m5/lm.py`, `research_m5/laws.py` (этап 112).

**Что это.** Языковая модель байтов, собранная по порядку Dream Machine: что можно держать точно, держится точно, сеть
только читает. Точные части — память корпуса («энциклопедия»: сколько раз какой байт шёл за последними k байтами и за
недописанным словом с одним-двумя словами перед ним в обучающем тексте; строится подсчётом за один проход, без
градиента, и заменяется на память другого корпуса без переучивания весов), память документа (те же счётчики по уже
прочитанной части документа) и стек парных знаков, найденных в сыром тексте (`laws.py`). Сеть — LSTM по байтам; маленький вентиль над ней смешивает сеть и памяти.
Последнее слово о закрывающих знаках — за стеком: знак, не подходящий к вершине, не запрещён, но стоит выученную цену.

**Что посчитано на процессоре** (README, этап 112; пороги названы заранее, проверочные корпуса до заморозки кода не
скачивались). На каждом корпусе 6 МБ обучающего текста, 1 МБ проверочного из источников (файлов, книг), которых в
обучении не было; все модели учатся 6 эпох. Мера — биты на байт проверочного текста, меньше — лучше:

{table}
Правильный закрывающий знак на коде там, где до открывающего больше 256 байтов: {far_text}. Дальние случаи — в
основном скобки внутри строк, символьных литералов и комментариев, где ошибается сам стек (README, этап 112,
`results/stage112/far.py`).

Итог проверочного прогона на процессоре: 6 порогов из 7, главный — «удалось» (ячейка впереди всех соперников на
пяти корпусах из пяти, в среднем на 17,8 % меньше битов, чем лучший); не выполнен порог о дальних закрывающих знаках.

**Вопрос к видеокарте.** Соперники на процессоре малы: 6 МБ текста и сети до 3 млн весов. Здесь им дают в десятки раз
больше весов (LSTM-1024, LSTM-2048, трансформер 512×6 с окном 512 байтов), dropout на выбор (берётся лучший по
проверочной части `valid`), и веса берутся той эпохи, где `valid` читается лучше всего. Ячейка dm-256 остаётся прежней
и переучивается здесь же; рядом ставится ячейка с большой сетью (dm-1024). Названо заранее:

- **перевес держится**, если dm-256 тратит меньше битов на байт, чем лучший из больших соперников, хотя бы на четырёх
  корпусах из пяти; **слабый** — на двух или трёх; **не держится** — на одном или ни на одном;
- **память нужна и большой сети**, если dm-1024 тратит меньше битов, чем LSTM-1024 (лучший dropout), на всех пяти
  корпусах.

Каким бы ни был исход, он честный в обе стороны: на таком объёме текста память сильна, а большим сетям тесно; чем
больше текста и весов, тем меньше должен быть перевес — это известно по работам о kNN-LM и о смешивании сетей с
счётчиками. Сколько его остаётся при весах в 40 раз больше — и есть вопрос.

Полный прогон на T4 — по грубой оценке 4–6 часов (на видеокарте это не запускалось). Его можно прервать и продолжить:
готовые журналы не пересчитываются, оборванное обучение продолжается с последней законченной эпохи; чтобы журналы
пережили обрыв сеанса, задайте `MX_BIG` — папку на подключённом диске. `MX_QUICK=1` — один корпус, маленькие сети,
несколько минут: проверить, что всё запускается (вывод не в счёт). `MX_CORPORA="py en"` — только названные корпуса.
''')
code('''
import importlib.util, os, subprocess, sys
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = bool(os.environ.get('MX_QUICK'))
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S112 = M5 + '/results/stage112'
BIG = os.environ.get('MX_BIG', ROOT + '/big112')
CORPORA = os.environ.get('MX_CORPORA', 'py' if QUICK else 'py c en wiki ru').split()
os.makedirs(BIG, exist_ok=True)

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tally = load(S112 + '/tally.py', 'tally112')
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print('ядер:', os.cpu_count(), '| устройство:', DEVICE, '| корпуса:', ' '.join(CORPORA))
if QUICK:
    print('быстрый режим: один корпус, маленькие сети, одна эпоха — вывод не в счёт')
''')
md('''
## Что посчитано на процессоре

Биты на байт проверочного текста; ниже — выбор закрывающего знака по расстоянию до открывающего и обмен энциклопедии:
веса, выученные на одном корпусе, читают другой с его памятью и без переучивания.
''')
code('''
!cd {S112} && python tally.py test
''')
md('''
## Корпуса

Скачиваются из постоянных источников (архив CPython 3.12.4, Project Gutenberg, enwik8, lib.ru) и режутся по тем же
правилам, что на процессоре; контрольные суммы печатаются — их можно сверить с `results/stage112/logs/test/sha256.txt`.
''')
code('''
!cd {S112} && python prep.py {' '.join(CORPORA)}
''')
md('''
## Что находит `laws.py` в сыром тексте

Пары знаков, которые ведут себя как скобки (поддержка — доля документов, где счёт сходится и не уходит ниже нуля), и
те из них, что вместе образуют один стек. Никакой грамматики языку не сообщается.
''')
code('''
sys.path.insert(0, M5)
import numpy as np, laws
for name in CORPORA:
    blob = open(f'{S112}/data/{name}/train.bin', 'rb').read()
    ends = np.fromfile(f'{S112}/data/{name}/train.idx', dtype=np.int64)
    docs = [blob[a:b] for a, b in zip([0] + list(ends[:-1]), ends)]
    found = laws.find_stack(docs)
    print(name, '|', ', '.join('%r %r поддержка %.3f, мимо вершины %.4f' % (bytes([a]), bytes([b]), s, m)
                               for a, b, s, m in found) or 'пар нет')
''')
md('''
## Ячейка и большие соперники

Для каждого корпуса: ячейка dm-256 (как на процессоре), ячейка с большой сетью dm-1024, LSTM-1024 и LSTM-2048 без
dropout и с dropout 0,3, трансформер 512×6 с окном 512 байтов без dropout и с dropout 0,1. Все учатся 6 эпох на тех же
6 МБ; веса берутся той эпохи, где проверочная часть `valid` читается лучше всего. Скорости обучения — по отладке на
процессоре: там LSTM-256 и LSTM-512 лучше всего учились при 4e-3, трансформер 256×4 — при 2e-3, а чем больше сеть, тем
ниже лучшая скорость; поэтому здесь 2e-3 и 1e-3 для LSTM-1024 и LSTM-2048 и 1e-3 для трансформера 512×6.
''')
code('''
EPOCHS = 1 if QUICK else 6
LIMIT = ['--limit', '500000'] if QUICK else []
if QUICK:
    MODELS = [('dm-48', ['--model', 'dm', '--hidden', '48']),
              ('lstm-64', ['--model', 'lstm', '--hidden', '64']),
              ('lstm-64-drop0.3', ['--model', 'lstm', '--hidden', '64', '--dropout', '0.3']),
              ('transformer-64x2', ['--model', 'transformer', '--hidden', '64', '--layers', '2', '--context', '128',
                                    '--lr', '0.001'])]
    CELL, CELL_BIG, SAME = 'dm-48', 'dm-48', 'lstm-64'
else:
    MODELS = [('dm-256', ['--model', 'dm', '--hidden', '256']),
              ('dm-1024', ['--model', 'dm', '--hidden', '1024', '--lr', '0.001']),
              ('lstm-1024', ['--model', 'lstm', '--hidden', '1024', '--lr', '0.002']),
              ('lstm-1024-drop0.3', ['--model', 'lstm', '--hidden', '1024', '--lr', '0.002', '--dropout', '0.3']),
              ('lstm-2048', ['--model', 'lstm', '--hidden', '2048', '--lr', '0.001']),
              ('lstm-2048-drop0.3', ['--model', 'lstm', '--hidden', '2048', '--lr', '0.001', '--dropout', '0.3']),
              ('transformer-512x6', ['--model', 'transformer', '--hidden', '512', '--layers', '6', '--context', '512',
                                     '--lr', '0.001']),
              ('transformer-512x6-drop0.1', ['--model', 'transformer', '--hidden', '512', '--layers', '6',
                                             '--context', '512', '--lr', '0.001', '--dropout', '0.1'])]
    CELL, CELL_BIG, SAME = 'dm-256', 'dm-1024', 'lstm-1024'

def finished(path):
    return os.path.exists(path) and any(l.startswith('RESULT') for l in open(path, errors='replace'))

for name in CORPORA:
    for label, options in MODELS:
        log = f'{BIG}/{name}__{label}.log'
        if finished(log):
            continue
        command = [sys.executable, M5 + '/lm.py', '--corpus', f'{S112}/data/{name}', '--epochs', str(EPOCHS),
                   '--device', DEVICE, '--point', f'{BIG}/{name}__{label}.point'] + options + LIMIT
        with open(log, 'a') as out:
            code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, cwd=M5)
        last = [l for l in open(log, errors='replace') if l.startswith('RESULT')]
        print(last[-1].strip() if last else f'{name} {label}: код {code}, см. {log}', flush=True)
''')
md('''
## Итог

Биты на байт проверочного текста. У каждого семейства больших соперников берётся вариант dropout, который лучше читает
`valid`. Строки «итог» — по правилам, названным в начале.
''')
code('''
rows = {}
for name in CORPORA:
    for label, _ in MODELS:
        log = f'{BIG}/{name}__{label}.log'
        for line in open(log, errors='replace') if os.path.exists(log) else []:
            if line.startswith('RESULT'):
                part = line.split()
                rows[(name, label)] = (float(part[6]), float(part[8]), int(part[4]))
families = {}
for label, _ in MODELS:
    families.setdefault(label.split('-drop')[0], []).append(label)
best = {}
for name in CORPORA:
    for family, labels in families.items():
        got = [(rows[(name, l)][0], l) for l in labels if (name, l) in rows]
        if got:
            best[(name, family)] = rows[(name, min(got)[1])] + (min(got)[1],)
order = list(families)
print('%-6s' % 'корпус' + ''.join('%22s' % f for f in order))
for name in CORPORA:
    print('%-6s' % name + ''.join(
        '%22s' % ('%.4f%s' % (best[(name, f)][1], ' (drop)' if 'drop' in best[(name, f)][3] else ''))
        if (name, f) in best else '%22s' % '-' for f in order))
print('%-6s' % 'весов' + ''.join('%22s' % ('%.1f млн' % (max(v[2] for (n, f2), v in best.items() if f2 == f) / 1e6))
                                 if any(f2 == f for _, f2 in best) else '%22s' % '-' for f in order))
rivals = [f for f in order if not f.startswith('dm')]
full = [n for n in CORPORA if (n, CELL) in best and all((n, f) in best for f in rivals)]
ahead = sum(best[(n, CELL)][1] < min(best[(n, f)][1] for f in rivals) for n in full)
print()
for n in full:
    r = min(rivals, key=lambda f: best[(n, f)][1])
    print('%-6s ячейка %s %.4f | лучший большой соперник %s %.4f | ячейке нужно на %.1f %% %s битов' % (
        n, CELL, best[(n, CELL)][1], r, best[(n, r)][1], abs(100 * (1 - best[(n, CELL)][1] / best[(n, r)][1])),
        'меньше' if best[(n, CELL)][1] < best[(n, r)][1] else 'больше'))
if QUICK:
    print('быстрый режим: итог не в счёт')
elif len(full) == 5:
    print('итог: перевес', 'держится' if ahead >= 4 else 'слабый' if ahead >= 2 else 'не держится',
          f'(ячейка впереди на {ahead} корпусах из 5)')
    both = [n for n in CORPORA if (n, CELL_BIG) in best and (n, SAME) in best]
    helped = sum(best[(n, CELL_BIG)][1] < best[(n, SAME)][1] for n in both)
    print('итог: память', 'нужна и большой сети' if helped == len(both) == 5 else 'большой сети нужна не везде',
          f'({CELL_BIG} впереди {SAME} на {helped} корпусах из {len(both)})')
else:
    print(f'посчитано корпусов: {len(full)} из 5 — итог называется по пяти')
''')
md('''
## Закрывающие знаки на расстоянии

Какой закрывающий знак модель считает самым вероятным там, где он стоит: доля верных по расстоянию до открывающего.
У ячейки это решает стек, найденный в тексте; у сетей — скрытое состояние или внимание в окне.
''')
code('''
print('%-6s %-28s' % ('корпус', 'модель') + ''.join('%14s' % d for d in ('1..16', '17..64', '65..256', '257..1024', '1025..')))
for name in CORPORA:
    for label, _ in MODELS:
        log = f'{BIG}/{name}__{label}.log'
        got = [l.split() for l in open(log, errors='replace') if l.startswith('CLOSING')] if os.path.exists(log) else []
        if got:
            print('%-6s %-28s' % (name, label) + ''.join(
                '%14s' % ('%.1f (%d)' % (100 * int(p[8]) / int(p[6]), int(p[6])) if int(p[6]) else '-') for p in got))
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/text.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/text.ipynb:', len(cells), 'cells')
