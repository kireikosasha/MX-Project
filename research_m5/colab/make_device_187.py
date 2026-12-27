"""Writes colab/device_187.ipynb, the notebook of stage 187: the device without pointers made from public files
(enwik8, enwik9, SQuAD) and the kept cell of stage 124 -- the cell reads the pages, a small reader over its states
gives the answer as a run of the page; on a graphics card bigger readers are taught next to the reader of the
processor.  Everything is done by results/stage187/device187.sh; the notebook downloads the files and runs it.

    python colab/make_device_187.py        (from research_m5/)
"""
import json
import os

CELL = 'enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep'
assert os.path.exists('colab/cells/' + CELL)
assert os.path.exists('colab/pointers/taken.jsonl')
for name in ('device187.sh', 'decide187.py'):
    assert os.path.exists('results/stage187/' + name), name

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# Устройство без указателей: ячейка читает страницу, читатель выдаёт ответ

Этап 187 (`research_m5/README.md`). Нужна видеокарта (хватит T4); без неё блокнот тоже идёт, но учит одного читателя.

**Что это.** Устройство из двух частей, 1 705 163 веса на всё:

- **ячейка** этапа 124 — LSTM по байтам со вторым слоем, памятью корпуса и **библиотекой**: чужой текст той же
  Википедии (900 МБ enwik9), сосчитанный без единого веса. 1 364 441 вес, `colab/cells/{CELL}`. Она умеет одно —
  предсказывать следующий байт, то есть язык; вопросам её никто не учил, и здесь она заморожена;
- **читатель** — идёт в обе стороны по словам страницы, у каждого слова получает состояния ячейки и числа поиска
  слов вопроса по странице (поиск без весов), сравнивает слово со словами вопроса и выбирает отрезок не длиннее
  16 слов: где ответ начинается и где кончается. 340 722 веса.

Знание лежит на странице, а не в весах: устройство получает страницу и вопрос и выдаёт ответ отрезком страницы.
Указателей прежних этапов (первое и второе чтение, 1,22 млн весов) в нём нет: этап 177 показал, что читателю они
мешают.

**Числа процессора** — тестовая половина вопросов людей (1 521 вопрос SQuAD v1.1 со страниц, которых устройство не
видело ни в каком обучении); точное совпадение / F1 по правилам SQuAD, со всеми ответами людей:

| | весов | вопрос под своей страницей | под страницей, которую нашёл поиск |
|---|---|---|---|
| устройство (этапы 177, 179) | 1,71 млн | 56,1 / 65,4 | 43,5 / 51,6 |
| GPT-2 small, доученный в той же школе, пишет ответ сам (этап 176) | 124,4 млн | 54,2 / 66,0 | 40,4 / 50,2 |

На правленой странице (этап 183: всюду, где стоял ответ, вписан ответ другого вопроса или выдуманная строка)
устройство выдаёт то, что стоит на странице, в 43,0 % и 48,5 % случаев, GPT-2 small — в 31,5 % и 37,1 %.

**Чего эти числа не говорят.** Устройство не пишет: оно выбирает отрезок страницы, и только там, где ответ — отрезок
страницы. Сравнение с GPT-2 small — это сравнение с моделью, которой такой выбор не дан: она пишет ответ сама.
Читатели, которые тоже выбирают отрезок и весят сотни миллионов, отвечают намного чаще (BERT-base на всём наборе
SQuAD v1.1 — около 81 / 88 по статье BERT; здесь не мерилось). Малые BERT, ученные в той же школе, мерит этап 184.
Вопросов 1 521 — граница шума около ±2,5 пункта.

**Что делает блокнот.**

1. Скачивает enwik8, enwik9 и SQuAD v1.1, сверяет их по sha256.
2. Делает тексты: пять школьных (76 653 вопроса обучающей части SQuAD, каждый под своей страницей; вопросы страницы
   стоят в случайном порядке) и три проверочных — вопрос в одиночку под своей страницей, под страницей, которую
   поиск нашёл первой среди 20 446 абзацев, и под своей страницей с правкой. Проверочные тексты сверяются с
   текстами процессора байт в байт.
3. Считает таблицы библиотеки за один проход по enwik9, и ячейка читает каждый текст один раз; её состояния на
   страницах сохраняются. Это самая долгая часть, и идёт она на процессоре.
4. Учит читателей поверх состояний (на видеокарте, если она есть): `free` — читатель процессора (0,34 млн весов,
   5 эпох); на видеокарте ещё `deepfree` (256 ячеек в два слоя, 2,01 млн весов), `widefree` (он же, с 256 числами от
   каждого слова вместо 64, 3,04 млн) и `longfree` (`widefree`, ученный втрое дольше, 15 эпох). Эпоха каждого
   выбирается по другой половине вопросов людей.
5. Читатели отвечают, `decide187.py` считает точное совпадение и F1 рядом с числами процессора и применяет правила.

**Правила** (названы в README до первого прогона; блокнот на видеокарте не шёл ни разу):

- **H — повторение.** `free` учится из того же зерна на тех же текстах, что на процессоре. Если точное совпадение
  на тестовой половине в пределах 2,0 пункта от 56,1 % и 43,5 % — «числа процессора повторились».
- **K — читатели побольше.** Лучший из `deepfree`, `widefree`, `longfree` против `free` на половине для отбора:
  +2,0 пункта и больше — «читатель побольше помогает»; −2,0 и меньше — «мешает»; иначе — «мало меняет».
- **A — правка страницы.** Читатель, лучший на половине для отбора: если на странице с чужим ответом точное
  совпадение со строкой страницы не меньше 0,85 от страницы как есть — «устройство идёт за страницей»; меньше
  0,60 — «не идёт»; иначе — «наполовину».

**Сколько это стоит.** Оценка, а не замер: 3–5 часов на T4, из них большая часть — процессор (таблицы около
получаса, состояния ячейки — восемь текстов по 10–20 минут), обучение `free` на процессоре идёт два часа, на
видеокарте должно идти минуты. Диска нужно около 30 ГБ (память корпуса 12 ГБ, состояния ячейки 10 ГБ), памяти
машины — около 12 ГБ, памяти видеокарты — около 7 ГБ под состояния ячейки шести текстов (если не хватит, они остаются
в памяти машины). Сделанный шаг второй раз не делается: после обрыва запустите ячейки заново.

**Настройки** (переменные окружения, до первой ячейки): `MX_QUICK=1` — быстрый проход на игрушечных размерах (числа
не в счёт, тестовая половина не читается); `MX_TEXTS=0..4` — сколько школьных текстов сделать сверх первого (с
меньшим числом H не сравнимо с процессором); `MX_READERS="free longfree"` — каких читателей учить; `MX_EDIT=0` — без
правленых страниц; `MX_KEEP=путь` — другая ячейка (правило H тогда не читается; состояния занимают две ширины
ячейки байт на байт страницы: ячейка шириной 512 — вдвое больше диска и памяти).
''')

code(f'''
import hashlib, json, os, random, subprocess, sys, urllib.request, zipfile
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = int(os.environ.get('MX_QUICK') or 0)
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S133, S187 = M5 + '/results/stage133', M5 + '/results/stage187'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
TAG = '-quick' if QUICK else ''
WORK = BIG + '/work187' + TAG
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG, 'в пути MX_BIG не должно быть пробелов'
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
TEXTS = int(os.environ.get('MX_TEXTS') or (1 if QUICK else 4))
KEEP = os.environ.get('MX_KEEP') or M5 + '/colab/cells/{CELL}'
print('ядер:', CORES, '| устройство:', DEVICE, '| школьных текстов:', 1 + TEXTS)
if DEVICE == 'cuda':
    print(torch.cuda.get_device_name(0), '| памяти видеокарты: %.1f ГБ' % (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
else:
    print('видеокарты нет: учится один читатель free, на процессоре' + ('' if QUICK else ' (около двух часов)'))
if QUICK:
    print('быстрый режим: библиотека из 90 МБ enwik9, игрушечное обучение — числа не в счёт')
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_ENWIK9=BIG + '/enwik9', MX_SQUAD=BIG + '/squad', MX_WORK=WORK,
           MX_MEMORY=BIG + '/cache-standard', MX_KEEP=KEEP, MX_TAKEN=M5 + '/colab/pointers/taken.jsonl',
           MX_TEXTS=str(TEXTS), MX_CORES=str(CORES), MX_QUICK=str(QUICK), MX_DEVICE=DEVICE)
LOG = BIG + '/device187' + TAG + '.log'

def stream(command, cwd=None, log=None):
    """One step: its lines are shown as they come (and kept in a log when one is named); it must end well."""
    out = open(log, 'a') if log else None
    job = subprocess.Popen(command, cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    for line in job.stdout:
        print(line, end='', flush=True)
        if out:
            out.write(line)
            out.flush()
    assert job.wait() == 0, (command, log)

def digest(path, kind='sha256'):
    h = hashlib.new(kind)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()
''')

md('''
## Публичные файлы

enwik8 и enwik9 — с сайта Hutter Prize (enwik9 начинается с enwik8), SQuAD v1.1 — с сайта набора. Каждый файл
сверяется по sha256.
''')

code('''
for name, want in (('enwik8', '2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8'),
                   ('enwik9', '159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc')):
    if not os.path.exists(f'{BIG}/{name}'):
        urllib.request.urlretrieve(f'https://mattmahoney.net/dc/{name}.zip', f'{BIG}/{name}.zip')
        zipfile.ZipFile(f'{BIG}/{name}.zip').extract(name, BIG)
        os.remove(f'{BIG}/{name}.zip')
    assert digest(f'{BIG}/{name}') == want, name + ' is not the file of the benchmark'
with open(f'{BIG}/enwik8', 'rb') as a, open(f'{BIG}/enwik9', 'rb') as b:
    assert a.read() == b.read(10 ** 8), 'enwik9 does not begin with enwik8'
os.makedirs(f'{BIG}/squad', exist_ok=True)
for name, want in (('train-v1.1.json', '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'),
                   ('dev-v1.1.json', '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9')):
    if not os.path.exists(f'{BIG}/squad/{name}'):
        urllib.request.urlretrieve('https://rajpurkar.github.io/SQuAD-explorer/dataset/' + name, f'{BIG}/squad/{name}')
    assert digest(f'{BIG}/squad/{name}') == want, name + ' is not the file of SQuAD v1.1'
print('enwik8, enwik9 и SQuAD v1.1 проверены')
''')

md('''
## Ячейка

Сохранённая ячейка лежит в репозитории. Её веса здесь не меняются.
''')

code('''
k = torch.load(KEEP, weights_only=True, map_location='cpu')
print('%s\\nsha256 %s… | весов: %d | ширина состояния: %d | слоёв: %d' % (
    os.path.basename(KEEP), digest(KEEP)[:16], sum(v.numel() for v in k['model'].values() if v.is_floating_point()),
    k['hidden'], k['depth']))
del k
''')

md('''
## Память корпуса

Память 90 МБ обучения считается теми же программами, что при обучении ячейки (`prepare133.py`); если в `MX_BIG`
осталась папка `cache-standard` от прежних блокнотов, это уже есть. Около 12 ГБ диска.
''')

code('''
stream([sys.executable, S133 + '/prepare133.py', BIG + '/enwik8', BIG + '/cache-standard'], S133, BIG + '/prepare133.log')
''')

md('''
## Тексты

Школьные тексты и три проверочных. Каждый текст — enwik8, в котором байты 95–100 МБ заменены страницами: заголовок,
абзац, вопрос и ответ. Школьные тексты должны выйти текстами этапов 164 и 168, проверочные — текстами этапов 162,
168 и 159, байт в байт: иначе шаг останавливается.
''')

code('''
stream(['bash', S187 + '/device187.sh', 'texts'], log=LOG)
''')

md('''
## Библиотека и состояния ячейки

Таблицы библиотеки для всех текстов считаются за один проход по enwik9 (без весов), потом ячейка читает каждый
текст один раз, и то, что входит в её выходной слой у каждого байта страниц, сохраняется (256 чисел на байт). Это
идёт на процессоре и занимает большую часть времени блокнота. Таблицы после этого удаляются.
''')

code('''
stream(['bash', S187 + '/device187.sh', 'states'], log=LOG)
''')

md('''
## Читатели, ответы и правила

Для каждого вопроса собирается, что читатель получает от страницы (`stage186/free186.py collect`: слова страницы,
числа поиска слов вопроса, места состояний — ни один указатель не спрашивается), потом учатся читатели
(`stage177/span177.py teach --blind`) и отвечают на вопросы людей. Если видеокарта откажет, читатель учится на
процессоре. В конце — таблица рядом с числами процессора и строки правил H, K, A.
''')

code('''
stream(['bash', S187 + '/device187.sh'], log=LOG)
''')

md('''
## Что устройство ответило

Двенадцать вопросов половины для отбора (не тестовой) под своей страницей: вопрос, ответ устройства, ответы людей.
''')

code('''
sys.path.insert(0, M5 + '/results/stage175')
from span175 import scores_of
gold = json.load(open(WORK + '/gold.json'))
asked = {}
for article in json.load(open(BIG + '/squad/dev-v1.1.json'))['data']:
    for paragraph in article['paragraphs']:
        for qa in paragraph['qas']:
            asked[qa['id']] = (article['title'].replace('_', ' '), qa['question'].strip())
rows = [json.loads(line) for line in open(WORK + '/answers/free.alone.jsonl')]
rows = [r for r in rows if r['part'] == 'dev']
right = sum(scores_of(r['answer'], gold[r['uuid']])[0] for r in rows)
print('free, половина для отбора: точное совпадение у %d из %d вопросов\\n' % (right, len(rows)))
random.Random(187).shuffle(rows)
for r in rows[:12]:
    title, question = asked.get(r['uuid'], ('?', '?'))
    people = list(dict.fromkeys(gold[r['uuid']]))
    print('[%s] %s\\n  устройство: %r %s\\n  люди: %s\\n' % (
        title, question, r['answer'], '— верно' if scores_of(r['answer'], gold[r['uuid']])[0] else '— нет',
        '; '.join(repr(a) for a in people)))
''')

md('''
## Что прислать обратно

Строки `H:`, `K:`, `A:` и таблицу над ними из вывода предпоследнего шага (они же в конце журнала
`MX_BIG/device187.log`), модель видеокарты и сколько шёл блокнот. Если шаг упал — последние строки его вывода и
журнал, который он назвал.

Что дальше, по README: какой ширины должна быть ячейка (этап 186 — читатель того же вида над ячейками шириной 64 и
128), библиотека, прочитанная один раз (этап 182), библиотека в десятки раз больше (этап 185), малые BERT как эталон
своего веса (этап 184).
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/device_187.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/device_187.ipynb:', len(cells), 'cells,', sum(c['cell_type'] == 'code' for c in cells), 'of them code')
