"""Writes colab/dmcell.ipynb, the notebook of stages 110 and 111 for a graphics card: the rivals of the cell made
larger and taught on more stories. The numbers of the processor runs in its first cell are read from the logs.

    python colab/make_dmcell.py        (from research_m5/)
"""
import importlib.util, json, sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

t110, t111 = load('results/stage110/tally.py', 't110'), load('results/stage111/tally.py', 't111')
S = 'results/stage110/logs/'
sets = [S + 'ladder', S + 'formal+results/stage109/logs/formal', S + 'automata+results/stage109/logs/automata']
ex = {}
for f in sets:
    for name, kinds in t110.read(f).items():
        fam = {}
        for k, row in kinds.items():
            fam[k.split('-')[0]] = fam.get(k.split('-')[0], False) or (len(row[0]) == 3 and all(x == 100.0 for x in row[0]))
        for k, v in fam.items():
            ex[k] = ex.get(k, 0) + v
rows = {}
for tag in ('ladder', 'formal'):
    rows.update({tag + '/' + k: v for k, v in t111.read('results/stage111/logs/' + tag).items()})
names = list(rows)
def mean(kind):
    got = [rows[n][kind][0] for n in names if kind in rows[n] and len(rows[n][kind][0]) == 3]
    return [round(sum(t[i] for t in got) / len(names), 1) for i in range(3)]
best = lambda fam: max((mean(f'{fam}-{w}') for w in (48, 128)), key=sum)
cell = t111.CELL
out = {'s110': {k: ex[k] for k in ('dm', 'lstm', 'stack', 'transformer')},
       's111': {'tasks': len(names), 'dm': mean(cell), 'lstm': best('lstm'), 'stack': best('stack'), 'transformer': best('transformer'),
                'sure': sum(a for n in names for a, _, _ in rows[n][cell][1]), 'wrong': sum(b for n in names for _, b, _ in rows[n][cell][1])}}
N = out
A, B = N["s110"], N["s111"]
cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})
three = lambda v: " / ".join(f"{x:.1f}" for x in v)
sure_text = f"{B['sure']:,}".replace(",", " ")

md(f'''
# Машина без весов против больших соперников

`research_m5/exact.py`, `research_m5/marks.py`, `research_m5/dmcell.py` (этапы 110 и 111).

**Что это.** Модель для последовательностей, собранная по порядку власти Dream Machine: память — только точные части без
весов (счётчики, стек, очередь, конечное состояние); правило находит не градиент, а точный поиск с ценой в битах;
метки слов (какие слова значат одно и то же) тоже выводятся точно, из пар рассказов, различающихся одним словом; ответ
«уверен», только когда каждый переход на пути встречался в выученном и ответ не зависит от неузнанных слов. Найденную
машину можно напечатать. Сеть остаётся запасным путём: там, где машина не нашлась, отвечает маленькая LSTM и «уверен»
не говорит.

**Что посчитано на процессоре** (слепые прогоны, пороги названы заранее; README, этапы 110 и 111). 2000 рассказов до
24 символов на задачу; проверки — все короткие рассказы, 60 по 100 символов и 60 по 500.

Символы даны (этап 110), 65 задач, «в точности» — 100 % на всех трёх проверках:

| | в точности из 65 |
|---|---|
| ячейка (точный поиск; 0 весов там, где машина найдена) | {A["dm"]} |
| LSTM (38 или 265 тыс. весов) | {A["lstm"]} |
| LSTM со стеком (21 или 127 тыс. весов) | {A["stack"]} |
| трансформер (57 или 397 тыс. весов) | {A["transformer"]} |

Рассказы словами (этап 111): каждый символ говорится одним из 300 слов, большинство редкие; {B["tasks"]} задач, средняя
доля верных последних ответов (короткие / 100 слов / 500 слов):

| | короткие / 100 / 500 |
|---|---|
| ячейка | {three(B["dm"])} |
| LSTM (лучший из двух размеров) | {three(B["lstm"])} |
| LSTM со стеком | {three(B["stack"])} |
| трансформер | {three(B["transformer"])} |

Уверенных ответов ячейки {sure_text}, неверных среди них {B["wrong"]} (все в одной задаче: машина найдена не та,
но объясняет всё выученное). У соперников среди ответов с вероятностью 0,99 и больше на длинных рассказах неверны
26–40 %.

**Вопрос к видеокарте.** Соперники там были малы, учились на 2000 рассказах и с одного зерна. Здесь им дают ширину 512
и вчетверо больше рассказов (8000). Ячейка остаётся прежней: её числа берутся из журналов репозитория (2000 рассказов).
Названо заранее:

- **символы**: считаются 20 задач на счётчики и порядок и 15 формальных языков (на конечных автоматах LSTM и так
  точен; `MX_ALL=1` считает и их). **Перевес держится**, если ячейка точна хотя бы на 5 задач из этих 35 больше, чем лучший из больших
  соперников; **слабый** — на 1–4; **не держится** — если любой из них её догоняет;
- **слова**: те же 20 задач лестницы этапа 111 и 15 формальных языков, рассказанные словами; проверки рассказаны теми
  же словами, что на процессоре. Сравнивается среднее по задачам и трём проверкам. **Перевес держится**, если у ячейки
  оно выше, чем у лучшего большого соперника, на 5 пунктов и больше; **слабый** — выше, но меньше чем на 5; **не
  держится** — не выше.

**Что уже видно на процессоре** (README, «Итог просмотра»: ширина 256, 4000 рассказов, шесть задач символами и шесть
словами). В точности большие соперники ячейку не догоняют: 0, 0 и 1 задача из шести при шести у ячейки. Но LSTM на
символах поднялся в среднем с 76,6 до 94,6 %; на словах ячейка впереди лучшего на 11,5 пункта, а на рассказах в 500
слов трансформер с ней наравне. Исход здесь не предрешён — затем и блокнот.

Полный прогон на T4 — по грубой оценке 5–8 часов (на видеокарте это не запускалось). Его можно прервать и продолжить:
задача, чей журнал полон, заново не считается; чтобы журналы пережили обрыв сеанса, задайте `MX_BIG` — папку на
подключённом диске. `MX_QUICK=1` — по одной задаче и маленькие сети, несколько минут: проверить, что всё запускается.
`MX_ALL=1` — все задачи и ещё ширина 128.
''')
code('''
import importlib.util, os, subprocess, sys
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK, ALL = bool(os.environ.get('MX_QUICK')), bool(os.environ.get('MX_ALL'))
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S109, S110, S111 = M5 + '/results/stage109', M5 + '/results/stage110', M5 + '/results/stage111'
BIG = os.environ.get('MX_BIG', ROOT + '/big111')

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

tally110, tally111 = load(S110 + '/tally.py', 'tally110'), load(S111 + '/tally.py', 'tally111')
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SYM = {'ladder': (S110 + '/ladder', S110 + '/logs/ladder'),
       'formal': (M5 + '/formal', S110 + '/logs/formal+' + S109 + '/logs/formal'),
       'automata': (S109 + '/automata', S110 + '/logs/automata+' + S109 + '/logs/automata')}
WORDS = {'ladder': (S111 + '/ladder', S111 + '/logs/ladder'), 'formal': (M5 + '/formal', S111 + '/logs/formal')}
WIDTHS, STORIES, EPOCHS = ('32', 400, 4) if QUICK else ('128 512' if ALL else '512', 8000, 60)
print('ядер:', os.cpu_count(), '| устройство:', DEVICE)

def run(jobs):
    print(len(jobs), 'задач')
    P = max(1, os.cpu_count())
    for i in range(0, len(jobs), P):
        procs = [subprocess.Popen(j, shell=True) for j in jobs[i:i + P]]
        for p in procs:
            p.wait()
        print(f'{min(i + P, len(jobs))} из {len(jobs)}', flush=True)

def names_of(folder, tag):
    names = sorted(d for d in os.listdir(folder) if os.path.exists(f'{folder}/{d}/family.py'))
    if tag == 'ladder' and not ALL:
        names = [n for n in names if '-finite-' not in n]
    return names[-1:] if QUICK else names
''')
md('''
## Что посчитано на процессоре

Этап 110 (символы даны): `ladder` — 30 новых задач (10 конечных автоматов, 10 машин со счётчиками, 10 задач на порядок),
`formal` — 15 формальных языков, `automata` — 20 случайных автоматов этапа 109. «exact» — 100 % на всех трёх проверках;
семейство соперников считается точным, если точен хотя бы один из двух его размеров.
''')
code('''
!cd {S110} && python tally.py logs/ladder logs/formal+../stage109/logs/formal logs/automata+../stage109/logs/automata | grep -v "^  [0-9]"
''')
md('''
Этап 111 (рассказы словами): 30 новых задач лестницы и 15 формальных языков. `dm-weighed` — ячейка; `dm-spare` и
`dm-most` — она же с другой догадкой там, где не уверена (запасная LSTM, когда прочтений слишком много; ответ
большинства прочтений).
''')
code('''
!cd {S111} && python tally.py logs/ladder logs/formal | grep -v "^  [0-9]"
''')
md('''
## Машину можно прочитать

Сначала символы: два вида скобок вперемешку (Shuffle-2, два счётчика) и скобки двух видов с вложением (Dyck-2, стек).
Потом Dyck-2, рассказанный 1200 словами: печатается, сколько слов получили метку по различающим парам, сколько узнано
после того, как найдена машина, и сама машина — в метках. Видеокарта не нужна; по минуте-две на задачу, почти всё
время — на составление проверочных рассказов.
''')
code('''
!cd {M5} && python exact.py formal 01-shuffle-2
!cd {M5} && python exact.py worlds 09-dyck-2
!cd {M5} && python marks.py worlds 09-dyck-2 --kinds dm
''')
md('''
## Большие соперники: символы

LSTM, LSTM со стеком и трансформер ширины 512 на 8000 рассказах той же задачи, 60 эпох. Проверки те же, что у ячейки.
Задача, чей журнал уже полон, заново не считается: прогон можно прервать и продолжить.
''')
code('''
jobs = []
for tag, (folder, _) in SYM.items():
    if tag == 'automata' and not ALL:
        continue
    os.makedirs(f'{BIG}/sym/{tag}', exist_ok=True)
    for name in names_of(folder, tag):
        log = f'{BIG}/sym/{tag}/{name}.log'
        if not (os.path.exists(log) and sum(l.startswith('RESULT') for l in open(log)) >= 3 * len(WIDTHS.split())):
            jobs.append(f'cd {M5} && python dmcell.py {folder} {name} --kinds lstm stack transformer --widths {WIDTHS} '
                        f'--stories {STORIES} --epochs {EPOCHS} --device {DEVICE} > {log} 2>&1')
run(jobs)
''')
code('''
def exact(rows, fam):
    return {name for name, kinds in rows.items() for kind, row in kinds.items()
            if kind.split('-')[0] == fam and row[0] and all(t == 100.0 for t in row[0])}

total = {}
for tag, (_, logs) in SYM.items():
    if not os.path.exists(f'{BIG}/sym/{tag}'):
        continue
    small, big = tally110.read(logs), tally110.read(f'{BIG}/sym/{tag}')
    names = sorted(big)
    line = {'ячейка (0 весов, 2000 рассказов)': exact(small, 'dm') & set(names)}
    for fam, word in (('lstm', 'LSTM'), ('stack', 'LSTM со стеком'), ('transformer', 'трансформер')):
        line[f'{word} малый (48/128, 2000)'] = exact(small, fam) & set(names)
        line[f'{word} большой ({WIDTHS.replace(" ", "/")}, {STORIES})'] = exact(big, fam)
    print(f'\\n{tag}: {len(names)} задач')
    for k, v in line.items():
        total[k] = total.get(k, 0) + len(v)
        print(f'  {k}: {len(v)}')
    for name in names:
        marks = ''.join('+' if name in v else '-' for v in line.values())
        if len(set(marks)) > 1:
            print(f'    {marks}  {name}')
print('\\nвсего, в точности:')
for k, v in total.items():
    print(f'  {k}: {v}')
best = max(v for k, v in total.items() if 'большой' in k)
cell = total['ячейка (0 весов, 2000 рассказов)']
print('\\nсимволы: перевес держится' if cell >= best + 5 else '\\nсимволы: перевес слабый' if cell > best else '\\nсимволы: перевес не держится',
      f'(ячейка {cell}, лучший большой соперник {best})')
if QUICK:
    print('быстрый режим: одна задача на набор и маленькие сети — вывод не в счёт')
''')
md('''
## Большие соперники: слова

Те же соперники на рассказах словами: к 2000 рассказам, на которых учили на процессоре, добавлено 6000 новых, а проверки
рассказаны словами первых 2000 — то есть те же самые, что у ячейки.
''')
code('''
jobs = []
for tag, (folder, _) in WORDS.items():
    os.makedirs(f'{BIG}/words/{tag}', exist_ok=True)
    for name in names_of(folder, tag):
        log = f'{BIG}/words/{tag}/{name}.log'
        if not (os.path.exists(log) and sum(l.startswith('RESULT') for l in open(log)) >= 3 * len(WIDTHS.split())):
            jobs.append(f'cd {M5} && python marks.py {folder} {name} --kinds lstm stack transformer --widths {WIDTHS} '
                        f'--stories {STORIES} --epochs {EPOCHS} --device {DEVICE} > {log} 2>&1')
run(jobs)
''')
code('''
small, big = {}, {}
for tag, (_, logs) in WORDS.items():
    b = tally111.read(f'{BIG}/words/{tag}')
    s = tally111.read(logs)
    big.update({f'{tag}/{k}': v for k, v in b.items()})
    small.update({f'{tag}/{k}': v for k, v in s.items() if k in b})
names = sorted(big)

def mean(rows, kind):
    got = [rows[n][kind][0] for n in names if kind in rows.get(n, {}) and len(rows[n][kind][0]) == 3]
    return [sum(t[i] for t in got) / len(names) for i in range(3)] if got else None

def show(label, v):
    print(f'  {label}: ' + ('нет' if v is None else ' / '.join(f'{x:.1f}' for x in v) + f'   (в среднем {sum(v) / 3:.1f})'))

print(f'{len(names)} задач; средняя доля верных последних ответов: короткие / 100 слов / 500 слов')
cell = mean(small, 'dm-weighed')
show('ячейка (2000 рассказов)', cell)
show('ячейка, догадка запасной LSTM', mean(small, 'dm-spare'))
show('ячейка, догадка по большинству прочтений', mean(small, 'dm-most'))
bests = []
for fam, word in (('lstm', 'LSTM'), ('stack', 'LSTM со стеком'), ('transformer', 'трансформер')):
    for w in (48, 128):
        show(f'{word}-{w} малый (2000)', mean(small, f'{fam}-{w}'))
    for w in WIDTHS.split():
        v = mean(big, f'{fam}-{w}')
        show(f'{word}-{w} большой ({STORIES})', v)
        if v:
            bests.append(sum(v) / 3)
            rows = [big[n][f'{fam}-{w}'][2] for n in names if f'{fam}-{w}' in big[n] and len(big[n][f'{fam}-{w}'][2]) == 3]
            sure, wrong = sum(r[1][0] + r[2][0] for r in rows), sum(r[1][1] + r[2][1] for r in rows)
            print(f'      уверен (вероятность 0,99 и больше) на рассказах по 100 и 500 слов: {sure}, неверно из них {wrong} ({100 * wrong / max(1, sure):.1f} %)')
sure = sum(a for n in names for a, _, _ in small.get(n, {}).get('dm-weighed', ([], [], [], {}))[1])
wrong = sum(b for n in names for _, b, _ in small.get(n, {}).get('dm-weighed', ([], [], [], {}))[1])
print(f'  ячейка: уверенных ответов {sure}, неверных среди них {wrong}')
if cell and bests:
    gap = sum(cell) / 3 - max(bests)
    print('\\nслова: перевес держится' if gap >= 5 else '\\nслова: перевес слабый' if gap > 0 else '\\nслова: перевес не держится',
          f'(ячейка {sum(cell) / 3:.1f}, лучший большой соперник {max(bests):.1f})')
if QUICK:
    print('быстрый режим: одна задача на набор и маленькие сети — вывод не в счёт')
''')
md('''
## Как читать

- Ячейка здесь не переучивается: её числа — из журналов `results/stage110/logs/` и `results/stage111/logs/`.
  Пересчитать их можно командами `python results/stage110/run110.py test` и `python results/stage111/run111.py test`
  (процессор, все ядра, по нескольку часов).
- Если большие соперники догоняют ячейку, значит, перевес был в данных и размере, а не в устройстве, и это надо
  записать в README как есть.
- Что здесь сравнивается на самом деле: вывод правил и меток классическими точными средствами против обучения сетей
  градиентом. Задачи — формальные, ответы без шума, слово значит одно и то же в любом месте. Годится ли это для языка,
  этот прогон не говорит.
''')
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(sys.argv[1] if len(sys.argv) > 1 else 'colab/dmcell.ipynb', 'w'), ensure_ascii=False, indent=1)
print('cells', len(cells))
