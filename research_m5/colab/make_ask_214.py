"""Writes colab/ask_214.ipynb, the notebook of stage 214: the device with no net (a dictionary counted from the
library, the look and the letters of a word, a kept reader) answers questions on pages that the one who runs it
writes.  Nothing is taught and no graphics card is needed; no net reads the pages, so a batch of pages takes
seconds.  By default the device is the light one (rule D of stage 221): the dictionary is counted from the first
90 MB of the library (enwik8) and the reader is `w090` of stage 212; with MX_LIBRARY=900 it is the dictionary of
900 MB (enwik9) and the reader `words` of stage 208.  The pages are read by results/stage214/own214.sh; the notebook
downloads enwik8 (and enwik9, only for the dictionary of 900 MB while it is not counted), and runs it: on the pages
of the example, and on the same pages with their facts changed.

    python colab/make_ask_214.py        (from research_m5/)
"""
import hashlib
import json
import os

READER, LIGHT = 'colab/readers/words.pt', 'colab/readers/w090.pt'
for name in ('colab/pages_189.json', 'colab/pages_214.json', READER, LIGHT, 'results/stage214/own214.sh',
             'results/stage189/text189.py', 'results/stage189/show189.py', 'results/stage208/enc208.py',
             'results/stage201/kind201.py'):
    assert os.path.exists(name), name
with open(READER, 'rb') as fh:
    SHA = hashlib.sha256(fh.read()).hexdigest()
with open(LIGHT, 'rb') as fh:
    SHA90 = hashlib.sha256(fh.read()).hexdigest()

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md('''
# Свой вопрос к устройству без сети: страница, вопрос, ответ за секунды

Этап 214 (`research_m5/README.md`). Видеокарта не нужна, ничего не учится. Страницу не читает никакая сеть: у слова
есть строка в словаре, сосчитанном из библиотеки, и читатель в 340 722 веса выбирает на странице отрезок-ответ.

**Устройство**:

- **словарь** — 100 чисел на слово, сосчитанные из первых 90 МБ Википедии (enwik8) без обучения: кто с кем стоит
  рядом, и разложение этой таблицы (`results/stage201/kind201.py vectors`); 73 809 слов. Блокнот считает его сам,
  один раз, меньше чем за минуту.
- **вид слова и его буквы** — 12 и 104 числа, считаются по самому слову (`results/stage208/enc208.py`): слово,
  которого в словаре нет — выдуманное имя, редкое число, — читается тоже.
- **читатель** `w090` этапа 212 — 340 722 веса, `colab/readers/w090.pt` (1,4 МБ): идёт по словам страницы,
  смотрит на слова вопроса и выбирает отрезок страницы не длиннее 16 слов. Учился на вопросах SQuAD над этим
  словарём. Это единственное в устройстве, что училось.

Это лёгкое устройство: 36 МБ загрузки и минута процессора. Тяжёлое — словарь из первых 900 МБ (enwik9, 294 196 слов,
около 12 минут счёта) и читатель `words` этапа 208 — включается настройкой `MX_LIBRARY=900`; дома оно отвечает так
же часто (этап 212), на медицинских вопросах BioASQ — чаще на 5 пунктов.

**Что измерено на процессоре** (этапы 208, 211 и 212; тестовая половина вопросов SQuAD, точное совпадение):

| | весов | своя страница | найденная страница | пять чужих наборов |
|---|---|---|---|---|
| **устройство без сети, словарь из 90 МБ** (этот блокнот) | 0,34 млн и словарь | 56,7 % | не мерилось | 24,9 % |
| устройство без сети, словарь из 900 МБ (`MX_LIBRARY=900`) | 0,34 млн и словарь | 55,8 % | 43,7 % | 25,6 % |
| устройство с ячейкой (`ask_189`) | 1,71 млн | 56,1 % | 43,5 % | 24,2 % |
| GPT-2 small, доученный целиком, пишет ответ сам | 124,4 млн | 54,2 % | 40,4 % | 32,7 % |

Знание лежит на странице, а не в весах. Строку, которой нет ни в каком словаре, устройство берёт со страницы так же
охотно, как обычную (1,08 от страницы как есть); прежнего ответа после правки страницы оно не дало ни разу из 1 424.
За страницей, где на месте ответа стоит ответ другого вопроса, оно идёт хуже устройства с ячейкой (0,82 против 0,94).
Эти три числа мерились со словарём из 900 МБ (этап 211); с малым словарём — только на страницах примера ниже:
12 правленых ответов из 12 (этап 220).

**Чего ждать.** Примерно каждый второй ответ на вопросы людей неверен, и это честное число; на коротких страницах
с простыми вопросами — лучше. Хуже всего: вопросы, где ответа на странице нет дословно (устройство всё равно выберет
отрезок), счёт и сравнение, длинные ответы, длинные страницы (страница читается кусками по 200 слов), не английский
текст, текст, не похожий на энциклопедию.

**Сколько это стоит.** Первый запуск: enwik8 (36 МБ) и счёт словаря из его первых 90 МБ — около 40 секунд на
процессоре, на одном потоке или на четырёх (этап 221: число потоков ответов не меняет); блокнот целиком из чистой
папки — 64 секунды на одном потоке (этап 220). Потом пачка страниц — секунды: страницы не читает ни ячейка, ни
проход по библиотеке; восемь страниц примера — 7 секунд. С `MX_LIBRARY=900` первый запуск дороже: enwik9 (322 МБ,
распакованный — 1 ГБ) и 694 секунды счёта на четырёх ядрах (этап 201); сколько памяти берёт этот счёт, мерит шаг
этапа 213. На Colab блокнот не шёл.
''')

md('''
## Настройки

- `MX_LIBRARY` — из скольких мегабайт библиотеки сосчитан словарь: `90` (по умолчанию; читатель `w090` этапа 212;
  enwik9 не нужен, словарь считается меньше чем за минуту) или `900` (читатель `words` этапа 208; нужен enwik9 и
  около 12 минут счёта). Читатель читает только над тем словарём, с которым учился.
- `MX_VECTORS` — готовый словарь (файл `kind201.py vectors` той же библиотеки), если он уже сосчитан где-то ещё.
  Словарь блокнота `floor_213.ipynb` в той же папке `MX_BIG` блокнот находит сам.
- `MX_BIG` — папка для больших файлов (общая с другими блокнотами: enwik8 и enwik9 там могут уже лежать).
''')

code('''
import hashlib, json, os, subprocess, sys, urllib.request, zipfile
ROOT = os.environ.get('MX_ROOT', '/content')
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S214 = M5 + '/results/stage214'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
WORK = BIG + '/own214'
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG, 'в пути MX_BIG не должно быть пробелов'
LIBRARY = int(os.environ.get('MX_LIBRARY') or 90)
assert LIBRARY in (900, 90), 'MX_LIBRARY — 900 или 90'
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
READER = M5 + ('/colab/readers/words.pt' if LIBRARY == 900 else '/colab/readers/w090.pt')
assert os.path.exists(READER), 'читателя над словарём из %d МБ в репозитории нет: %s' % (LIBRARY, READER)
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_ENWIK9=BIG + '/enwik9', MX_WORK=WORK, MX_LIBRARY=str(LIBRARY),
           MX_CORES=str(CORES), MX_READER=READER)
VECTORS = os.environ.get('MX_VECTORS') or ''
for there in (WORK + '/vectors/counted-%05d.npz' % LIBRARY, BIG + '/work213/vectors/counted-%05d.npz' % LIBRARY):
    if not VECTORS and os.path.exists(there):
        VECTORS = there  # counted before: by this notebook or by floor_213.ipynb
if VECTORS:
    ENV['MX_VECTORS'] = VECTORS
LOG = BIG + '/own214.log'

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

assert digest(READER) == ('{SHA}' if LIBRARY == 900 else '{SHA90}'), 'the reader is not the kept reader'
print('ядер:', CORES, '| словарь из', LIBRARY, 'МБ библиотеки:', VECTORS or 'будет сосчитан', '| читатель:',
      os.path.basename(READER), '— 340 722 веса')
'''.replace('{SHA}', SHA).replace('{SHA90}', SHA90))

md('''
## Публичные файлы

enwik8 — с сайта Hutter Prize: в его проверочную часть кладутся страницы, а по первым 90 МБ считаются частоты слов
для поиска слов вопроса на странице; из тех же 90 МБ считается словарь. enwik9 нужен только с `MX_LIBRARY=900`,
пока словарь из 900 МБ не сосчитан. Каждый файл сверяется по sha256.
''')

code('''
need = [('enwik8', '2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8')]
if LIBRARY == 900 and not VECTORS:
    need.append(('enwik9', '159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc'))
for name, want in need:
    if not os.path.exists(f'{BIG}/{name}'):
        urllib.request.urlretrieve(f'https://mattmahoney.net/dc/{name}.zip', f'{BIG}/{name}.zip')
        zipfile.ZipFile(f'{BIG}/{name}.zip').extract(name, BIG)
        os.remove(f'{BIG}/{name}.zip')
    assert digest(f'{BIG}/{name}') == want, name + ' is not the file of the benchmark'
print('проверены:', ', '.join(name for name, _ in need))
''')

md('''
## Страницы и вопросы

Впишите свои страницы в `PAGES` и поставьте `EXAMPLE = False`. У страницы есть заголовок, текст и вопросы; вопрос —
строка или `{"q": "вопрос", "a": ["ответ для сверки", ...]}` (с ответом для сверки блокнот посчитает точное
совпадение). Пишите по-английски, как в энциклопедии; вопрос кончайте вопросительным знаком.

Устройство видит последние 256 слов перед ответом. Страница длиннее читается кусками по 200 слов с перекрытием
наполовину, и берётся ответ того куска, где устройство увереннее; так надёжность ниже, чем на короткой странице.

С `EXAMPLE = True` читаются восемь выдуманных страниц репозитория (`colab/pages_189.json`, 24 вопроса): города,
люди и приборы, которых нет, — ответ на такой вопрос нельзя знать, его можно только прочесть. Устройство с ячейкой
(блокнот `ask_189`) ответило на них верно 19 раз из 24, устройство без сети на процессоре — 21 раз (этап 214).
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

`own214.sh`: в первый раз считает словарь (один раз на папку `MX_BIG/own214`) и частоты слов enwik8; потом страницы
становятся текстом (каждый вопрос в одиночку под своей страницей, на месте ответа — дефис: после вопроса на странице
нет ничего от ответа), каждое слово получает свои 256 чисел без всякой сети, читатель выдаёт отрезок страницы. Рядом
с ответом — доля, которую читатель даёт этому отрезку среди всех отрезков страницы. Повторный запуск на тех же
страницах только печатает ответы. Чтобы спросить ещё, поменяйте `PAGES` и запустите две ячейки снова: это секунды.
''')

code('''
def ask(pages_file):
    ENV['MX_PAGES'] = pages_file
    stream(['bash', S214 + '/own214.sh'], log=LOG)

ask(PAGES_FILE)
''')

md('''
## Правка страницы: ответ идёт за страницей

Четыре страницы примера, в которых заменены факты (`colab/pages_214.json`): другой основатель, другая высота маяка,
другая премия, другая фирма. Вопросы те же, слово в слово. Устройство, у которого знание лежит на странице, должно
ответить по-новому: в его весах нет ни Velmora, ни её основателя. На процессоре — 12 верных ответов из 12 (этап 214).
Со своими страницами то же самое делается руками: поправьте текст в `PAGES` и спросите снова.
''')

code('''
if EXAMPLE and not os.environ.get('MX_PAGES'):
    ask(M5 + '/colab/pages_214.json')
''')

md('''
## Что прислать обратно

- Последние строки вывода обеих ячеек (`OWN189: ...`, `own214 done: the pages took ... seconds`) и, если не жалко,
  сами страницы с ответами (`answers.txt` в папке, которую назвала последняя строка): на каких вопросах устройство
  ошиблось.
- Сколько минут шёл счёт словаря и хватило ли памяти.
''')

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/ask_214.ipynb', 'w'), ensure_ascii=False, indent=1)
wide = max(len(line) for c in cells if c["cell_type"] == "markdown" for line in "".join(c["source"]).split("\n"))
print("colab/ask_214.ipynb: %d cells, %d of them code; the widest line of the text is %d" % (
    len(cells), sum(c["cell_type"] == "code" for c in cells), wide))
