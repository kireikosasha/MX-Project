"""Writes colab/ask_189.ipynb, the notebook of stage 189: the device of the processor (the kept cell of stage 124 and
the kept reader blind of stage 177) answers questions on pages that the one who runs it writes.  Nothing is taught
and no graphics card is needed.  The pages are read by results/stage190/quick190.sh (the short reading: the cell
reads the pages and a kilobyte after them) or, when the pages are too many for it or the long reading is asked for,
by results/stage189/own189.sh; the notebook downloads enwik8 and enwik9, counts the memory of the corpus and runs
one of the two.  The library is the first 90 MB of enwik9 unless 900 is asked for.

    python colab/make_ask_189.py        (from research_m5/)
"""
import hashlib
import json
import os

CELL = 'enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep'
READER = 'colab/readers/blind.pt'
assert os.path.exists('colab/cells/' + CELL)
assert os.path.exists('colab/pages_189.json')
for name in ('own189.sh', 'text189.py', 'show189.py'):
    assert os.path.exists('results/stage189/' + name), name
for name in ('quick190.sh', 'short190.py'):
    assert os.path.exists('results/stage190/' + name), name
with open(READER, 'rb') as fh:
    SHA = hashlib.sha256(fh.read()).hexdigest()

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# Свой вопрос к устройству: страница, вопрос, ответ

Этап 189 (`research_m5/README.md`). Видеокарта не нужна, ничего не учится: блокнот берёт готовое устройство
процессора и даёт ему ваши страницы и ваши вопросы.

**Устройство** — 1 705 163 веса:

- **ячейка** этапа 124 — 1 364 441 вес, `colab/cells/{CELL}`:
  LSTM по байтам с памятью корпуса и библиотекой — чужим текстом Википедии, сосчитанным без единого веса. Умеет
  одно: предсказывать следующий байт. Заморожена.
- **читатель** `blind` этапа 177 — 340 722 веса, `{READER}`: идёт по словам страницы, у каждого слова
  получает состояния ячейки и числа поиска слов вопроса и выбирает отрезок страницы не длиннее 16 слов. Учился на
  вопросах SQuAD.

Знание лежит на странице, а не в весах: что на странице написано, то устройство и выдаёт (этап 183: на странице с
подменённым ответом оно выдаёт то, что на ней стоит, почти так же часто, как на обычной, — 43,0 % против 45,7 %).

**Чего ждать.** На тестовой половине вопросов SQuAD устройство отвечает точно на 56,1 % вопросов (GPT-2 small,
доученный в той же школе и пишущий ответ сам, — на 54,2 %; этапы 176–179). На вопросах других наборов — этап 188
(`README.md`; к выходу этого блокнота мог быть ещё не измерен). То есть примерно каждый второй ответ неверен, и это
честное число. Что устройство умеет хуже всего: вопросы, где ответа на странице нет дословно (оно всё равно выберет
отрезок), счёт и сравнение, длинные ответы, не английский текст, текст, не похожий на энциклопедию.

**Чего блокнот не делает.** Он не интерактивен: каждая новая пачка страниц — это проход по библиотеке (enwik9),
минуты на процессоре. Сама ячейка читает страницы за секунды. Задайте сразу все страницы и вопросы.

**Сколько это стоит** (числа процессора с четырьмя ядрами; блокнот на Colab не шёл, на двух ядрах будет дольше):
файлы — 5 минут; память корпуса — один раз, около получаса и 12 ГБ диска; пачка страниц — 2,5–3 минуты с
библиотекой 90 МБ (этап 190: 149–177 секунд, из них проход по библиотеке — 93–106, ячейка — 3–4, читатель — 5) и
около 20 минут с библиотекой 900 МБ. Малая библиотека ответам почти ничего не стоит (этап 189: 55,8 % против 56,1 %
на своей странице). Памяти — около 12 ГБ.
''')

md('''
## Настройки

- `MX_LIBRARY` — сколько мегабайт enwik9 читается как библиотека: `90` (по умолчанию) или `900` (как в этапах
  175–183; пачка страниц тогда — около 20 минут).
- `MX_READING` — `short` (по умолчанию): ячейка читает только страницы, одним потоком; ответы те же, что у длинного
  чтения (этап 190: у 259 вопросов из 259). `long` — как до этапа 190: ячейка читает 5 МБ текста, 8–10 минут с
  библиотекой 90 МБ. Страницы, которые вместе занимают больше 311 000 байт, читаются длинным чтением сами.
- `MX_BIG` — папка для больших файлов (общая с блокнотом `device_187.ipynb`: если он уже шёл, enwik8, enwik9 и
  память корпуса там уже есть).
''')

code(f'''
import hashlib, json, os, subprocess, sys, urllib.request, zipfile
ROOT = os.environ.get('MX_ROOT', '/content')
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S133, S189, S190 = M5 + '/results/stage133', M5 + '/results/stage189', M5 + '/results/stage190'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
WORK = BIG + '/own189'
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG, 'в пути MX_BIG не должно быть пробелов'
LIBRARY = int(os.environ.get('MX_LIBRARY') or 90)
assert LIBRARY in (900, 90), 'MX_LIBRARY — 90 или 900'
READING = os.environ.get('MX_READING') or 'short'
assert READING in ('short', 'long'), 'MX_READING — short или long'
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
KEEP = M5 + '/colab/cells/{CELL}'
READER = M5 + '/{READER}'
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_ENWIK9=BIG + '/enwik9', MX_MEMORY=BIG + '/cache-standard',
           MX_WORK=WORK, MX_LIBRARY=str(LIBRARY), MX_CORES=str(CORES), MX_KEEP=KEEP, MX_READER=READER)
LOG = BIG + '/own189.log'

def stream(command, cwd=None, log=None, good=(0,)):
    """One step: its lines are shown as they come (and kept in a log when one is named); it must end well."""
    out = open(log, 'a') if log else None
    job = subprocess.Popen(command, cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
    for line in job.stdout:
        print(line, end='', flush=True)
        if out:
            out.write(line)
            out.flush()
    code = job.wait()
    assert code in good, (command, log, code)
    return code

def digest(path, kind='sha256'):
    h = hashlib.new(kind)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()

assert digest(READER) == '{SHA}', 'the reader is not the reader of stage 177'
print('ядер:', CORES, '| библиотека:', LIBRARY, 'МБ enwik9 | чтение:', READING,
      '| читатель: blind этапа 177, 340 722 веса')
''')

md('''
## Публичные файлы

enwik8 и enwik9 — с сайта Hutter Prize (enwik9 начинается с enwik8). Каждый файл сверяется по sha256.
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
print('enwik8 и enwik9 проверены')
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
## Страницы и вопросы

Впишите свои страницы в `PAGES` и поставьте `EXAMPLE = False`. У страницы есть заголовок, текст и вопросы; вопрос —
строка или `{"q": "вопрос", "a": ["ответ для сверки", ...]}` (с ответом для сверки блокнот посчитает точное
совпадение). Пишите по-английски, как в энциклопедии; вопрос кончайте вопросительным знаком.

Устройство видит последние 256 слов перед ответом. Страница длиннее читается кусками по 200 слов с перекрытием
наполовину, и берётся ответ того куска, где устройство увереннее; так надёжность ниже, чем на короткой странице.

С `EXAMPLE = True` читаются восемь выдуманных страниц репозитория (`colab/pages_189.json`, 24 вопроса): города,
люди и приборы, которых нет, — ответ на такой вопрос нельзя знать, его можно только прочесть.
''')

code('''
EXAMPLE = True
PAGES = [
    {"title": "Velmora",
     "text": """Velmora is a harbour town on the northern coast of the island of Kessin. It was founded in 1482 by
the merchant Aldo Brennick, who built the first stone pier there. The lighthouse of Velmora, completed in 1764, is
41 metres tall and is the oldest building in the town.""",
     "questions": ["Who founded Velmora?",
                   {"q": "How tall is the lighthouse of Velmora?", "a": ["41 metres"]}]},
]
if os.environ.get('MX_PAGES'):
    PAGES_FILE = os.environ['MX_PAGES']
elif EXAMPLE:
    PAGES_FILE = M5 + '/colab/pages_189.json'
else:
    PAGES_FILE = WORK + '/pages.json'
    json.dump(PAGES, open(PAGES_FILE, 'w'), ensure_ascii=False, indent=1)
pages = json.load(open(PAGES_FILE))
print('страниц: %d, вопросов: %d (%s)' % (len(pages), sum(len(p['questions']) for p in pages), PAGES_FILE))
''')

md('''
## Устройство читает и отвечает

`quick190.sh` (короткое чтение) или `own189.sh` (длинное): страницы становятся текстом (каждый вопрос в одиночку под
своей страницей, на месте ответа — дефис: после вопроса на странице нет ничего от ответа); для текста считаются
таблицы библиотеки (проход по enwik9), ячейка читает его один раз, читатель выдаёт отрезок страницы. Рядом с ответом —
доля, которую читатель даёт этому отрезку среди всех отрезков страницы. Повторный запуск на тех же страницах только
печатает ответы. Короткое чтение в первый раз считает и оставляет в `MX_BIG/own189/tops` продолжения памяти корпуса
(0,7 ГБ, полминуты); дальше они берутся с диска.
''')

code('''
ENV['MX_PAGES'] = PAGES_FILE
code = stream(['bash', S190 + '/quick190.sh'], log=LOG, good=(0, 2)) if READING == 'short' else 2
if code == 2:  # the long reading is asked for, or the pages are too many for the short one (quick190.sh said so)
    stream(['bash', S189 + '/own189.sh'], log=LOG)
''')

md('''
## Что прислать обратно

- Последние строки вывода (`OWN189: ...`, `QUICK190 seconds: ...`) и, если не жалко, сами страницы с ответами
  (`answers.txt` в папке, которую назвала последняя строка): на каких вопросах устройство ошиблось.
- Сколько минут шла последняя ячейка, с какой библиотекой (`MX_LIBRARY`) и каким чтением (`MX_READING`).
''')

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/ask_189.ipynb', 'w'), ensure_ascii=False, indent=1)
wide = max(len(line) for c in cells if c["cell_type"] == "markdown" for line in "".join(c["source"]).split("\n"))
print("colab/ask_189.ipynb: %d cells, %d of them code; the widest line of the text is %d" % (
    len(cells), sum(c["cell_type"] == "code" for c in cells), wide))
