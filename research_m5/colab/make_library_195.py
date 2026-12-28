"""Writes colab/library_195.ipynb, the notebook of stage 195: the device of stage 182 made from public files (enwik8,
enwik9, SQuAD) and the kept cell of stage 124 -- a library that is read once.  The cell reads every paragraph of
SQuAD once, before any question, and every question once, apart from the pages; a search with no weights finds pages;
a small reader over the kept states gives the answer as a run of one of the pages or says that there is no answer.
On a graphics card readers taught longer and bigger are taught next to the reader of the processor.  Everything is
done by results/stage195/library195.sh; the notebook downloads the files and runs it.

    python colab/make_library_195.py        (from research_m5/)
"""
import json
import os

CELL = 'enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep'
assert os.path.exists('colab/cells/' + CELL)
assert os.path.exists('colab/pointers/taken.jsonl')
for name in ('library195.sh', 'decide195.py', 'found195.py'):
    assert os.path.exists('results/stage195/' + name), name

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# Библиотека, прочитанная один раз: модель + энциклопедия + поиск

Этап 195 (`research_m5/README.md`). Нужна видеокарта (хватит T4); без неё блокнот тоже идёт, но учит одного читателя
и долго.

**Что это.** Устройство собрано так, как должна быть собрана «основная модель с энциклопедией»: знание лежит в
библиотеке, прочитанной заранее, а не в весах.

- **Ячейка** этапа 124 — LSTM по байтам со вторым слоем, памятью корпуса и библиотекой чужого текста (900 МБ enwik9,
  сосчитанного без единого веса). 1 364 441 вес, `colab/cells/{CELL}`. Она умеет одно — предсказывать следующий
  байт, то есть язык; вопросам её никто не учил, и здесь она заморожена.
- **Библиотека** — все 20 446 абзацев SQuAD (абзацы Википедии, 21,6 МБ), каждый — страница без вопросов под ней.
  Ячейка читает библиотеку **один раз, до любого вопроса**; её состояния на словах страниц сохраняются.
- **Вопрос** ячейка тоже читает один раз, отдельно от страниц.
- **Поиск** без весов находит страницы по словам вопроса: BM25 по словам (этап 156) и новый закон этапа 193 —
  слова, куски слов по четыре знака и пары соседних слов.
- **Читатель** (340 723 веса) идёт по словам найденной страницы и вопроса по сохранённым состояниям, сравнивает
  слова и выбирает отрезок не длиннее 16 слов. Отрезки трёх найденных страниц и «ответа нет» делят одну
  вероятность: читатель сам говорит, с какой страницы отвечает, и молчит, когда ответа нет ни на одной.

При вопросе ячейка не читает ничего: лишняя страница стоит один проход читателя (на процессоре 1,5 мс).

**Числа процессора** — тестовая половина вопросов людей (1 521 вопрос SQuAD v1.1 со страниц, которых устройство не
видело ни в каком обучении; страницу ищет поиск среди всех 20 446); точное совпадение / F1 по правилам SQuAD, со
всеми ответами людей:

| | весов | страниц читает | точное совпадение / F1 |
|---|---|---|---|
| устройство, первая найденная страница, поиск по словам (этап 182) | 1,71 млн | 1 | 42,7 / 49,9 |
| устройство, три найденные страницы, поиск по словам (этап 182) | 1,71 млн | 3 | 45,9 / 53,4 |
| устройство, три найденные страницы, новый поиск (этап 194) | 1,71 млн | 3 | 46,5 / 54,3 |
| GPT-2 small, доученный в той же школе, пишет ответ сам (этап 176) | 124,4 млн | 1, поиск по словам | 40,4 / 50,2 |
| для сравнения: устройство со страницей самого вопроса, без поиска | 1,71 млн | 1 | 54,8 / 63,5 |

**Чего эти числа не говорят.** Устройство не пишет: оно выбирает отрезок страницы, и только там, где ответ — отрезок
страницы. GPT-2 small читал одну страницу, устройство — три: при равной одной странице разница 2,4 пункта, и она
внутри шума (1 521 вопрос, около ±2,5 пункта). Читатели, которые тоже выбирают отрезок и весят сотни миллионов,
отвечают намного чаще (BERT-base на всём SQuAD v1.1 — около 81 / 88 по статье BERT; здесь не мерилось). Прочитанная
библиотека тяжела: 4,8 ГБ состояний на 21,6 МБ текста. Вопросы SQuAD люди писали, глядя на абзац, — поиску по общим
словам это льстит.

**Что делает блокнот.**

1. Скачивает enwik8, enwik9 и SQuAD v1.1, сверяет их по sha256.
2. Собирает вопросы (76 653 вопроса обучающей части SQuAD и 3 108 вопросов проверки) в один текст без страниц и
   библиотеку из пяти текстов; оба поиска находят страницы каждому вопросу. Текст вопросов, список страниц и
   найденное обоими поисками сверяются с процессором: должны совпасть в точности.
3. Считает таблицы ячейки за один проход по enwik9, и ячейка читает шесть текстов (вопросы и библиотеку) по одному
   разу. Это идёт на процессоре.
4. Учит читателей поверх состояний (на видеокарте, если она есть): `pair` — читатель процессора (страницы поиска по
   словам, 4 эпохи); на видеокарте ещё `seek` (в школе и на проверке — страницы нового поиска, 8 эпох) и `deep` (он
   же, 256 ячеек в два слоя и 256 чисел от каждого слова, 3,04 млн весов). Эпоха каждого выбирается по половине
   вопросов для отбора.
5. Читатели отвечают по первым 1, 3, 5 и 10 найденным страницам и по странице самого вопроса; `decide195.py`
   считает точное совпадение и F1 рядом с числами процессора и применяет правила.

**Правила** (названы в README до первого прогона; блокнот на видеокарте не шёл ни разу):

- **H — повторение.** `pair` учится из того же зерна на тех же страницах, что на процессоре. Если точное совпадение
  на тестовой половине с одной и с тремя страницами поиска по словам в пределах 2,0 пункта от 42,7 % и 45,9 % —
  «числа процессора повторились».
- **K — читатель, ученный дольше.** Лучший из `seek` и `deep` против `pair` на половине для отбора, три страницы
  нового поиска: +2,0 пункта и больше — «помогает»; −2,0 и меньше — «мешает»; иначе — «мало меняет».
- **E — против эталона.** Читатель, лучший на половине для отбора, с тремя страницами нового поиска на тестовой
  половине против 40,4 % у GPT-2 small (число процессора): +3,0 пункта и больше — «устройство отвечает чаще
  эталона»; −3,0 и меньше — «реже»; иначе — «так же часто».

**Сколько это стоит.** Оценка, а не замер: 3–4 часа на T4. Таблицы — около получаса, чтение шести текстов ячейкой —
по 10–20 минут на двух ядрах. Обучение `pair` на процессоре идёт 7,7 часа (эпоха — почти два часа); на видеокарте
оно не мерилось и должно идти минуты на эпоху. Диска нужно около 25 ГБ (память корпуса 12 ГБ, состояния ячейки
6 ГБ), памяти машины — около 12 ГБ, памяти видеокарты — около 6 ГБ под состояния (если не хватит, они остаются в
памяти машины). Сделанный шаг второй раз не делается: после обрыва запустите ячейки заново.

**Настройки** (переменные окружения, до первой ячейки): `MX_QUICK=1` — быстрый проход на игрушечных размерах (числа
не в счёт, тестовая половина не читается); `MX_READERS="pair seek"` — каких читателей учить; `MX_PAIR_EPOCHS`,
`MX_LONG_EPOCHS` — эпохи `pair` (4) и `seek`, `deep` (8); `MX_KEEP=путь` — другая ячейка (правило H тогда не
читается).
''')

code(f'''
import hashlib, json, math, os, random, subprocess, sys, urllib.request, zipfile
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = int(os.environ.get('MX_QUICK') or 0)
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S133, S195 = M5 + '/results/stage133', M5 + '/results/stage195'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
TAG = '-quick' if QUICK else ''
WORK = BIG + '/work195' + TAG
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG, 'в пути MX_BIG не должно быть пробелов'
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
KEEP = os.environ.get('MX_KEEP') or M5 + '/colab/cells/{CELL}'
print('ядер:', CORES, '| устройство:', DEVICE)
if DEVICE == 'cuda':
    print(torch.cuda.get_device_name(0), '| памяти видеокарты: %.1f ГБ' % (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
else:
    print('видеокарты нет: учится один читатель pair, на процессоре' + ('' if QUICK else ' (около восьми часов)'))
if QUICK:
    print('быстрый режим: библиотека ячейки из 90 МБ enwik9, игрушечное обучение — числа не в счёт')
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_ENWIK9=BIG + '/enwik9', MX_SQUAD=BIG + '/squad', MX_WORK=WORK,
           MX_MEMORY=BIG + '/cache-standard', MX_KEEP=KEEP, MX_TAKEN=M5 + '/colab/pointers/taken.jsonl',
           MX_CORES=str(CORES), MX_QUICK=str(QUICK), MX_DEVICE=DEVICE)
LOG = BIG + '/library195' + TAG + '.log'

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
## Вопросы, библиотека и поиск

Вопросы берутся из школьных текстов и текста проверки (их ячейка не читает) и ставятся в один текст без страниц.
Библиотека — пять текстов: enwik8, в котором байты 95–100 МБ заменены страницами (заголовок статьи и абзац, без
вопросов). Поиск по словам находит каждому вопросу школы три страницы среди страниц обучающего набора, каждому
вопросу проверки — десять среди всех; новый поиск делает то же по своему закону. Текст вопросов, список страниц и
найденное обоими поисками должны совпасть с процессором, иначе шаг останавливается.
''')

code('''
stream(['bash', S195 + '/library195.sh', 'texts'], log=LOG)
''')

md('''
## Ячейка читает вопросы и библиотеку — один раз

Таблицы ячейки для шести текстов считаются за один проход по enwik9 (без весов), потом ячейка читает каждый текст
один раз, и то, что входит в её выходной слой у каждого слова, сохраняется (256 чисел). Это идёт на процессоре и
занимает большую часть времени блокнота. Таблицы после этого удаляются. Больше ячейка не нужна: ни при обучении
читателей, ни при ответе.
''')

code('''
stream(['bash', S195 + '/library195.sh', 'states'], log=LOG)
''')

md('''
## Читатели, ответы и правила

Читатели учатся над вопросом и тремя найденными страницами (`stage182/pair182.py teach`) и отвечают на вопросы людей
по первым 1, 3, 5 и 10 найденным страницам и по странице самого вопроса. Если видеокарта откажет, читатель учится на
процессоре. В конце — таблица рядом с числами процессора и строки правил H, K, E.
''')

code('''
stream(['bash', S195 + '/library195.sh'], log=LOG)
''')

md('''
## Что устройство ответило

Двенадцать вопросов половины для отбора (не тестовой): вопрос, ответ читателя `pair` по трём страницам нового поиска,
с какой страницы он взят, ответы людей. «Молчит» — там, где «ответа нет» получает больше половины вероятности.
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
titles = [json.loads(line)['title'] for line in open(WORK + '/lib/lib-pages.jsonl')]
pages = {}
for line in open(WORK + '/lib/found-seek.jsonl'):
    r = json.loads(line)
    if r['part'] == 'dev':
        pages[r['uuid']] = r['found']
rows = [json.loads(line) for line in open(WORK + '/answers/pair.seek.jsonl')]
rows = [r for r in rows if r['part'] == 'dev']
right = sum(scores_of(r['3']['answer'], gold[r['uuid']])[0] for r in rows)
print('pair, половина для отбора, три страницы нового поиска: точное совпадение у %d из %d вопросов\\n' % (right, len(rows)))
random.Random(195).shuffle(rows)
for r in rows[:12]:
    title, question = asked.get(r['uuid'], ('?', '?'))
    said = r['3']
    people = list(dict.fromkeys(gold[r['uuid']]))
    where = titles[pages[r['uuid']][said['page']]].replace('_', ' ')
    print('[%s] %s\\n  устройство: %r — со страницы %d из найденных («%s»)%s %s\\n  люди: %s\\n' % (
        title, question, said['answer'], said['page'] + 1, where,
        '; молчит' if said['none'] > math.log(0.5) else '',
        '— верно' if scores_of(said['answer'], gold[r['uuid']])[0] else '— нет',
        '; '.join(repr(a) for a in people)))
''')

md('''
## Что прислать обратно

Строки `H:`, `K:`, `E:` и таблицу над ними из вывода предпоследнего шага (они же в конце журнала
`MX_BIG/library195.log`), модель видеокарты, сколько шёл блокнот и сколько секунд шла эпоха читателя (строки
`epoch … taught` в `work195/logs/teach-*.log`). Если шаг упал — последние строки его вывода и журнал, который он
назвал.

Что дальше, по README: библиотека в десятки раз больше SQuAD (этап 185), короткое чтение найденной страницы вместо
хранения состояний (этап 190), индекс вместо прохода по библиотеке (этап 191), малые BERT как эталон своего веса
(этап 184), ширина ячейки (этап 186).
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/library_195.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/library_195.ipynb:', len(cells), 'cells,', sum(c['cell_type'] == 'code' for c in cells), 'of them code')
