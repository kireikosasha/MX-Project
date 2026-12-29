"""Writes colab/floor_213.ipynb, the notebook of stage 213: the device with no net, and a ladder of its readers.  The
device is built from nothing: a library (enwik9), a dictionary counted from it with nothing taught, and a reader over
what the dictionary says of the words of a page -- the only thing that is taught.  The reader is made wider and
deeper, rung after rung; each answers the questions of SQuAD and of five other sets.  Everything is done by
results/stage213/floor213.sh; the notebook downloads the public files and runs it.

    python colab/make_floor_213.py        (from research_m5/)
"""
import json
import os

assert os.path.exists('colab/pointers/taken.jsonl')
for name in ('floor213.sh', 'decide213.py'):
    assert os.path.exists('results/stage213/' + name), name

# the reader of 128 units, 1 layer over the same dictionary on the processor (stage 208), the test parts
FLOOR = dict(home=55.8, five=(42.7, 31.4, 6.8, 18.1, 29.0))  # five: re, nq, drop, hotpot, bio
ROWS = (
    ('без сети и без словаря: вид слова и его буквы + читатель 128 × 1 (этап 208)', '0,34 млн',
     dict(home=50.2, five=(36.4, 27.3, 6.6, 16.4, 22.5))),
    ('**без сети: словарь + читатель 128 × 1 (этап 208, процессор)**', '0,34 млн', FLOOR),
    ('устройство с ячейкой: ячейка + читатель (этапы 177, 188)', '1,36 + 0,34 млн',
     dict(home=56.1, five=(39.2, 28.9, 6.1, 18.6, 28.0))),
    ('BERT-tiny замороженный + читатель (этап 205)', '4,37 + 0,34 млн',
     dict(home=58.1, five=(41.0, 30.1, 6.2, 19.2, 25.1))),
    ('BERT-mini замороженный + читатель (этап 207)', '11,1 + 0,34 млн',
     dict(home=61.47, five=(44.37, 35.48, 9.89, 22.67, 26.77))),
    ('BERT-mini, доученный целиком (этапы 184, 200)', '11,1 млн',
     dict(home=63.0, five=(46.6, 36.2, 9.8, 30.1, 31.6))),
    ('GPT-2 small, доученный целиком, пишет ответ сам (этапы 165, 188)', '124,4 млн',
     dict(home=54.2, five=(57.3, 27.5, 12.2, 33.6, 33.0))),
)


def row_of(label, weights, known):
    mid = sum(known['five']) / 5
    return '| %s | %s | %s | %s | %s | %s |' % (
        label, weights, ('%.1f' % known['home']).replace('.', ','),
        ' | '.join(('%.1f' % v).replace('.', ',') for v in known['five']), ('%.1f' % mid).replace('.', ','),
        ('%.2f' % (mid / known['home'])).replace('.', ','))


SETS = (('RelationExtraction', '845668398356208246605fa1f363de63b45848c946d56514edcc8d00d12530ea'),
        ('NaturalQuestionsShort', '2ba8b2181b520f81b49d62c0e4a23819f33d5dec0e8cf4a623edcda0feb73530'),
        ('DROP', '3f7b6b8131cd523d4451e98cf24adc53a92519763597261d28ae83f3920849ab'),
        ('HotpotQA', '43bb9291525d8b59229ba327b67cca42f0a9c23798c455f6fbe813e9979cca84'),
        ('BioASQ', 'd8f237baea33bd0f4a664ef37ccd893cc682fd9458383dc1d1b8eb4685bb9efc'))

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md('''
# Устройство без сети и лестница его читателей

Этап 213 (`research_m5/README.md`). Нужна видеокарта (хватит T4); без неё блокнот учит одного читателя — того, что
процессор уже выучил в этапе 208.

**Что это.** Устройство этого репозитория отвечает на вопрос отрезком страницы: знание лежит на странице, а не в
весах. До этапа 208 под читателем стояла замороженная ячейка — сеть в 1,36 млн весов, которая умеет одно: читать.
Этап 208 убрал и её. О каждом слове страницы говорится только то, что можно сказать, ничего не уча:

- **вектор слова из словаря** — 100 чисел, сосчитанных из библиотеки (900 МБ Википедии): какие слова стоят рядом с
  какими, и разложение этой таблицы. Ни одного шага обучения; счёт — минуты на процессоре;
- вид слова (заглавная буква, цифры, длина), его буквы, знаки перед ним.

Поверх — читатель: 340 722 веса, единственное, что учится (школа SQuAD, пять проходов). Дома, на вопросах SQuAD, такое
устройство отвечает так же часто, как устройство с ячейкой и как GPT-2 small, доученный целиком; весов, которые
учились, у него в 365 раз меньше, чем у GPT-2 small, а сети, которая читала бы текст заранее, нет вовсе. Под
страницей, которую нашёл поиск по библиотеке, оно отвечает так же часто, как с ячейкой (43,7 % и 43,5 %; GPT-2 small
— 40,4 %); строку, которой нет ни в одном словаре, берёт со страницы; ответа, которого на странице уже нет, не даёт
(этап 211). Библиотеку при этом не надо читать сетью: описать 5 МБ текста — 9 секунд одного ядра.

**Вопрос блокнота.** Читатель — всё, что в устройстве учится. **Как растёт чтение, если растить только его?** На
процессоре один читатель учится час с четвертью, и лестницу там не пройти; на видеокарте это минуты.

| ступень | читатель | зачем |
|---|---|---|
| 128 × 1 | 128 единиц в обе стороны, один слой — как на процессоре | повторить число процессора |
| 64 × 1 | вдвое уже | сколько стоит ширина вниз |
| 256 × 1, 512 × 1 | вдвое и вчетверо шире | растёт ли чтение с шириной |
| 128 × 2, 256 × 2, 256 × 3 | два и три слоя | нужна ли глубина |

Каждая ступень — та же школа, то же зерно, эпоха выбирается по половине вопросов для отбора. Словарь, тексты и
состояния слов у всех ступеней одни.

**Числа процессора** — тестовые части, точное совпадение по правилам SQuAD; пять чужих наборов — проверочные файлы
MRQA 2019, которых не было ни в какой школе; «доля» — середина пяти наборов, делённая на домашнее число:

| | весов учится | дома (SQuAD) | RelationExtraction | NaturalQuestions | DROP | HotpotQA | BioASQ | середина пяти | доля |
|---|---|---|---|---|---|---|---|---|---|
ROWS

**Правила** (названы в README до первого прогона; блокнот на видеокарте не шёл ни разу). Все — по тестовым частям,
точное совпадение:

- **H — повторение.** Читатель 128 × 1 на видеокарте против чисел этапа 208 на процессоре (дома и середина пяти
  наборов): оба в пределах 2,0 пункта — «числа процессора повторились».
- **S — растёт ли чтение с размером читателя.** Читатели одного слоя: домашнее число самого большого минус самого
  малого, делённое на число удвоений весов между ними: 1,0 пункта на удвоение и больше — «растёт»; 0,3 и меньше —
  «не растёт»; иначе — «растёт немного».
- **D — нужна ли глубина.** При самой большой ширине, где есть и читатель одного слоя, и читатель глубже (на
  видеокарте это 256 единиц): лучший из читателей в два и три слоя минус читатель одного слоя, дома: +1,5 пункта и
  больше — «нужна»; +0,5 и меньше — «не нужна»; иначе — «нужна немного».
- **T — достаёт ли устройство без сети до замороженной сети.** Лучший читатель лестницы (выбирается по половине
  для отбора, не по тестовой) против замороженного BERT-mini под читателем устройства (61,5 % дома; 11,1 млн
  весов, читавших текст заранее): не дальше 2,0 пункта вниз — «достаёт».
- **B — несёт ли большой читатель широту.** Доля лучшего читателя: 0,55 и больше — «несёт»; 0,47 и меньше — «не
  несёт»; иначе — «несёт немного».

**Чего эти числа не скажут.** Зерно одно; в тестовой половине SQuAD 1 521 вопрос (шум около ±2,5 пункта), в пяти
наборах 5 833. Страница не видит вопроса: читатель смотрит на слова вопроса, но слова страницы описаны заранее и
одинаково для любого вопроса — так библиотеку можно описать один раз. Сети, которые читают вопрос и страницу вместе
(BERT-base на SQuAD — около 81 % по статье BERT), здесь не эталон: мерится, сколько даёт устройство, в котором
учится только читатель. Словарь на видеокарте считается заново, и разложение может выйти чуть другим, чем на
процессоре, — для этого правило H.

**Сколько это стоит.** Оценка, а не замер: около полутора часов на T4. Тексты — около четверти часа на
процессоре; словарь из 900 МБ — 12 минут на четырёх ядрах процессора (на двух ядрах Colab — дольше); состояния
слов восьми текстов — минуты; читатель 128 × 1 на процессоре учится 75 минут, на видеокарте должны быть минуты,
у широких — дольше. Диска нужно около 14 ГБ, памяти видеокарты — около 7 ГБ под состояния школьных текстов (если
не хватит, они остаются в памяти машины). Сделанный шаг второй раз не делается: после обрыва запустите ячейки
заново.

**Настройки** (переменные окружения, до первой ячейки): `MX_QUICK=1` — быстрый проход на первых 200 000 байт каждого
текста со словарём из 90 МБ (числа не в счёт, тестовые части не читаются); `MX_RUNGS="128:1 512:1"` — какие
читатели учить (единицы:слои; правила читаются по тем, что есть); `MX_LIBRARY_MB` — из скольких МБ библиотеки
считать словарь (кратно 90; по умолчанию 900); `MX_SPAN_EPOCHS` — эпох читателя (по умолчанию 5, как на
процессоре); `MX_LEAN=1` — мало диска: состояния школьных текстов (5 ГБ) убираются, как только выучены все
читатели.
'''.replace('ROWS', '\n'.join(row_of(*r) for r in ROWS)))

code('''
import hashlib, json, os, random, subprocess, sys, urllib.request, zipfile
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = int(os.environ.get('MX_QUICK') or 0)
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S213 = M5 + '/results/stage213'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
TAG = '-quick' if QUICK else ''
WORK = os.environ.get('MX_WORK') or BIG + '/work213' + TAG
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG + WORK, 'в путях MX_BIG и MX_WORK не должно быть пробелов'
import torch
DEVICE = os.environ.get('MX_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
RUNGS = (os.environ.get('MX_RUNGS') or ('128:1 64:1 256:1 512:1 128:2 256:2 256:3' if DEVICE != 'cpu' else '128:1')).split()
MB = int(os.environ.get('MX_LIBRARY_MB') or (90 if QUICK else 900))
LIBRARY = 'enwik8' if MB == 90 else 'enwik9'  # the first 90 MB of enwik9 are the first 90 MB of enwik8
print('ядер:', CORES, '| устройство:', DEVICE, '| читатели:', ' '.join(RUNGS), '| словарь из', MB, 'МБ', LIBRARY)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), '| памяти видеокарты: %.1f ГБ' % (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
elif not os.environ.get('MX_RUNGS'):
    print('видеокарты нет: учится один читатель, 128 единиц и один слой (то, что процессор сделал в этапе 208)')
if QUICK:
    print('быстрый режим: первые 200 000 байт каждого текста, игрушечное обучение — числа не в счёт')
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_LIBRARY=BIG + '/' + LIBRARY, MX_LIBRARY_MB=str(MB), MX_SQUAD=BIG + '/squad',
           MX_MRQA=BIG + '/mrqa', MX_WORK=WORK, MX_TAKEN=M5 + '/colab/pointers/taken.jsonl', MX_RUNGS=' '.join(RUNGS),
           MX_CORES=str(CORES), MX_QUICK=str(QUICK), MX_DEVICE=DEVICE)
LOG = BIG + '/floor213' + TAG + '.log'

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

def fetch(url, path, want, what):
    """A public file: downloaded if it is not there, and it must be the file that was measured."""
    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path + '.part')
        os.replace(path + '.part', path)
    assert digest(path) == want, what + ' is not the file that was measured: ' + path
''')

md('''
## Публичные файлы

enwik8 и enwik9 — с сайта Hutter Prize (enwik9 начинается с enwik8; в enwik8 вкладываются страницы, из enwik9
считается словарь; в быстром режиме enwik9 не нужен), SQuAD v1.1 — с сайта набора, пять чужих наборов — проверочные
файлы MRQA 2019. Каждый файл сверяется по sha256. Готовых сетей блокнот не скачивает: их в устройстве нет.
''')

code('''
for name, want in (('enwik8', '2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8'),
                   ('enwik9', '159b85351e5f76e60cbe32e04c677847a9ecba3adc79addab6f4c6c7aa3744bc')):
    if name == 'enwik9' and LIBRARY != 'enwik9':
        continue
    if not os.path.exists(f'{BIG}/{name}'):
        urllib.request.urlretrieve(f'https://mattmahoney.net/dc/{name}.zip', f'{BIG}/{name}.zip')
        zipfile.ZipFile(f'{BIG}/{name}.zip').extract(name, BIG)
        os.remove(f'{BIG}/{name}.zip')
    assert digest(f'{BIG}/{name}') == want, name + ' is not the file of the benchmark'
if LIBRARY == 'enwik9':
    with open(f'{BIG}/enwik8', 'rb') as a, open(f'{BIG}/enwik9', 'rb') as b:
        assert a.read() == b.read(10 ** 8), 'enwik9 does not begin with enwik8'
os.makedirs(f'{BIG}/squad', exist_ok=True)
for name, want in (('train-v1.1.json', '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'),
                   ('dev-v1.1.json', '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9')):
    fetch('https://rajpurkar.github.io/SQuAD-explorer/dataset/' + name, f'{BIG}/squad/{name}', want, name)
os.makedirs(f'{BIG}/mrqa', exist_ok=True)
for name, want in SETS_HERE:
    fetch(f'https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/{name}.jsonl.gz', f'{BIG}/mrqa/{name}.jsonl.gz', want, name)
print('enwik8, %sSQuAD v1.1 и пять наборов MRQA проверены' % ('enwik9, ' if LIBRARY == 'enwik9' else ''))
'''.replace('SETS_HERE', repr(SETS)))

md('''
## Словарь и лестница

Один шаг делает всё (`results/stage213/floor213.sh`): тексты (школьные тексты SQuAD, вопросы людей в одиночку под
своей страницей, пять чужих наборов — проверочные тексты сверяются с текстами процессора байт в байт); словарь —
векторы слов, сосчитанные из библиотеки (`kind201.py vectors`); состояния слов каждого текста без сети
(`enc208.py`); потом читатель за читателем: школа, ответы. В конце — таблица рядом с числами процессора и строки
правил. Если видеокарта откажет, шаг идёт на процессоре.
''')

code('''
stream(['bash', S213 + '/floor213.sh'], log=LOG)
''')

md('''
## Что читатели ответили

Десять вопросов SQuAD из половины для отбора (не тестовой): вопрос, ответ каждого читателя, ответы людей.
''')

code('''
sys.path.insert(0, M5 + '/results/stage175')
from span175 import scores_of
NAMES = [r.replace(':', '-') for r in RUNGS]
gold = json.load(open(WORK + '/gold.json'))
said = {name: {} for name in NAMES}
for name in NAMES:
    for line in open(f'{WORK}/rungs/{name}/answers/reader.alone.jsonl'):
        r = json.loads(line)
        said[name][r['uuid']] = r['answer']
with open(f'{WORK}/texts/alone8', 'rb') as f:
    f.seek(95 * 10 ** 6)
    page = f.read(5 * 10 ** 6)
asked = []
for line in open(f'{WORK}/texts/alone-probes.jsonl'):
    p = json.loads(line)
    if p['part'] == 'dev' and all(p['uuid'] in said[name] for name in NAMES):
        question = page[page.rfind(b'\\n', 0, p['at']) + 1:p['at']].decode('utf-8', 'replace').strip()
        asked.append((question, p['uuid']))
random.Random(213).shuffle(asked)
for question, uuid in asked[:10]:
    print(question)
    for name in NAMES:
        print('  %-7s %r %s' % (name + ':', said[name][uuid], '— верно' if scores_of(said[name][uuid], gold[uuid])[0] else '— нет'))
    print('  люди: %s\\n' % '; '.join(repr(a) for a in dict.fromkeys(gold[uuid])))
''')

md('''
## Что прислать обратно

Строки `H:`, `S:`, `D:`, `T:`, `B:` и таблицу над ними из вывода шага лестницы (они же в конце журнала
`MX_BIG/floor213.log`), модель видеокарты и сколько шёл блокнот. Если шаг упал — последние строки его вывода и
журнал, который он назвал.

Что дальше, по README: если чтение растёт с читателем и достаёт до замороженной сети — в устройстве незачем
держать сеть, которая читает текст заранее: всё, что учится, — читатель, а язык лежит в словаре, сосчитанном из
библиотеки; следующий вопрос — где читатель перестаёт расти. Если не растёт — потолок устройства без сети найден,
и следующий шаг — своя малая сеть над словарём (этап 209) или читатель, который видит вопрос и страницу вместе.
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/floor_213.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/floor_213.ipynb:', len(cells), 'cells,', sum(c['cell_type'] == 'code' for c in cells), 'of them code')
