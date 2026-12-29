"""Writes colab/grow_216.ipynb, the notebook of stage 216: a ladder of cells of words.  The device is built from
nothing: a library (enwik9), a dictionary counted from it with nothing taught, a small net of our own that reads
words (taught on the plain text of the library to tell the next word and the word before), and the reader of the
device over the dictionary and the net.  The net is taught on more text and made wider, rung after rung; each rung
answers the questions of SQuAD and of five other sets.  Everything is done by results/stage216/grow216.sh; the
notebook downloads the public files and runs it.

    python colab/make_grow_216.py        (from research_m5/)
"""
import json
import os

assert os.path.exists('colab/pointers/taken.jsonl')
for name in ('grow216.sh', 'cell216.py', 'decide216.py'):
    assert os.path.exists('results/stage216/' + name), name

# the cell of 256 units taught on 89 MB under the reader on the processor (stage 209, mix), the test parts
BASE = dict(home=59.6, five=(43.9, 33.4, 7.5, 20.4, 25.7))  # five: re, nq, drop, hotpot, bio
ROWS = (
    ('без сети: словарь + читатель (этап 208)', '0,34 млн', dict(home=55.8, five=(42.7, 31.4, 6.8, 18.1, 29.0))),
    ('**словарь + ячейка на словах (256 единиц, 89 МБ текста) + читатель (этап 209, процессор)**',
     '0,89 + 0,34 млн', BASE),
    ('словарь + та же ячейка на 356 МБ текста + читатель (этап 216, процессор)', '0,89 + 0,34 млн',
     dict(home=60.7, five=(45.1, 33.6, 7.7, 21.9, 24.0))),
    ('ячейка на байтах + читатель (этапы 177, 188)', '1,36 + 0,34 млн',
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
# Лестница ячейки на словах: своя малая сеть над словарём

Этап 216 (`research_m5/README.md`). Нужна видеокарта (хватит T4); без неё блокнот учит одну ступень — ту, что
процессор уже прошёл в этапе 209.

**Что это.** Устройство этого репозитория отвечает на вопрос отрезком страницы: знание лежит на странице, а не в
весах. В весах — только умение читать, и его в устройстве три слоя:

- **словарь** — 100 чисел на слово, сосчитанных из библиотеки (900 МБ Википедии): какие слова стоят рядом с
  какими, и разложение этой таблицы. Ни одного шага обучения, минуты счёта;
- **ячейка на словах** — малая сеть, которая читает слова подряд в обе стороны и учится на голом тексте
  библиотеки угадывать соседнее слово. Слово входит в неё числами словаря, и угадать слово значит показать на его
  числа: таблиц слов сеть не учит, все её веса — веса, которые читают. На процессоре: 0,89 млн весов, 24 минуты
  школы на 89 МБ текста;
- **читатель** — 0,34 млн весов над словарём и ячейкой; он один учится на вопросах (школа SQuAD, пять проходов).

Готовых сетей в устройстве нет: всё, что учится, учится здесь же, с нуля. Дома, на вопросах SQuAD, такое устройство
на процессоре отвечает чаще, чем без ячейки (59,6 % против 55,8 %), не реже замороженного BERT-tiny под тем же
читателем (58,1 %; 4,4 млн весов, читавших миллиарды слов) и чаще GPT-2 small, доученного целиком (54,2 %;
124 млн).

**Вопрос блокнота.** Ячейка на процессоре недоучена: она видела десятую часть библиотеки, и второй проход по
тексту ещё давал ей 0,1 бита. **Как растёт чтение, если дать ячейке больше текста и больше ширины?** На процессоре
одна ступень — два с лишним часа; на видеокарте это минуты. Вторую ступень (256:356:1) процессор прошёл сам (этап 216):
60,7 % дома против 59,6 % — +1,1 пункта, в пределах шума; ширина и вся библиотека остаются видеокарте.

| ступень | ячейка | зачем |
|---|---|---|
| 256:89:2 | 256 единиц в каждой половине, 89 МБ текста, два прохода — как на процессоре | повторить число процессора |
| 256:356:1 | та же ширина, вчетверо больше текста, один проход (шагов вдвое больше) | растёт ли чтение с текстом |
| 512:356:1 | вдвое шире (2,5 млн весов) на том же тексте | растёт ли чтение с шириной |
| 512:890:1 | вдвое шире и почти вся библиотека | верх лестницы |

Читатель у всех ступеней один и тот же (128 единиц, один слой), та же школа, то же зерно; эпоха выбирается по
половине вопросов для отбора. Словарь и тексты у всех ступеней одни.

**Числа процессора** — тестовые части, точное совпадение по правилам SQuAD; пять чужих наборов — проверочные файлы
MRQA 2019, которых не было ни в какой школе; «доля» — середина пяти наборов, делённая на домашнее число:

| | весов учится | дома (SQuAD) | RelationExtraction | NaturalQuestions | DROP | HotpotQA | BioASQ | середина пяти | доля |
|---|---|---|---|---|---|---|---|---|---|
ROWS

**Правила** (названы в README до первого прогона; блокнот на видеокарте не шёл ни разу). Все — по тестовым частям,
точное совпадение:

- **H — повторение.** Ступень 256:89:2 на видеокарте против чисел этапа 209 на процессоре (дома и середина пяти
  наборов): оба в пределах 2,0 пункта — «числа процессора повторились».
- **G — растёт ли чтение с текстом.** Ступень 256:356:1 минус ступень 256:89:2, дома: +1,5 пункта и больше —
  «растёт»; +0,5 и меньше — «не растёт»; иначе — «растёт немного».
- **W — растёт ли чтение с шириной.** Ступень 512:356:1 минус ступень 256:356:1, дома: те же пороги.
- **T — достаёт ли своя ячейка до готовой сети.** Лучшая ступень (выбирается по половине для отбора, не по
  тестовой) против замороженного BERT-mini под тем же читателем (61,5 % дома; 11,1 млн весов, читавших миллиарды
  слов): на 1,0 пункта выше и больше — «чаще»; на 1,0 ниже и больше — «реже»; иначе — «так же часто».
- **B — несёт ли большая ячейка широту.** Доля лучшей ступени: 0,55 и больше — «несёт»; 0,47 и меньше — «не
  несёт»; иначе — «несёт немного».

**Чего эти числа не скажут.** Зерно одно; в тестовой половине SQuAD 1 521 вопрос (шум около ±2,5 пункта), в пяти
наборах 5 833. Больше текста здесь — это и больше шагов школы ячейки: правило G их не разделяет. Страница не видит
вопроса: слова страницы описаны заранее и одинаково для любого вопроса — так библиотеку можно описать один раз.
Сети, которые читают вопрос и страницу вместе (BERT-base на SQuAD — около 81 % по статье BERT), здесь не эталон.
Словарь на видеокарте считается заново, и разложение может выйти чуть другим, чем на процессоре, — для этого
правило H.

**Сколько это стоит.** Оценка, а не замер: около двух часов на T4. Тексты — около четверти часа на процессоре;
словарь из 900 МБ — 12 минут на четырёх ядрах (на двух ядрах Colab дольше; если рядом лежит словарь блокнота
`floor_213`, берётся он); школа ячейки на процессоре — 24 минуты на первую ступень, на видеокарте должны быть
минуты, у верхней ступени — дольше; чтение девяти текстов ячейкой и школа читателя — на каждую ступень. Диска нужно
около 16 ГБ (состояния одной ступени — 9 ГБ, они убираются, как только ступень ответила), памяти видеокарты —
около 7 ГБ под состояния школьных текстов (если не хватит, они остаются в памяти машины). Памяти машины школа
ячейки на 356 МБ текста берёт 4,5 ГБ (замер процессора); на 890 МБ по той же мере выйдет около 10 ГБ — это
оценка, не замер, и у машины с 12,7 ГБ это впритык: школа говорит своё число в последней строке; если памяти не
хватит, уберите верхнюю ступень (`MX_RUNGS`). Сделанный шаг второй раз не делается: после обрыва запустите ячейки
заново.

**Настройки** (переменные окружения, до первой ячейки): `MX_QUICK=1` — быстрый проход на первых 200 000 байт
каждого текста со словарём из 90 МБ и ячейкой, ученной на 2 МБ (числа не в счёт, тестовые части не читаются);
`MX_RUNGS="256:89:2 1024:890:1"` — какие ячейки учить (единицы:МБ текста:проходы; правила читаются по тем, что
есть); `MX_LIBRARY_MB` — из скольких МБ библиотеки считать словарь (кратно 90; по умолчанию 900);
`MX_SPAN_EPOCHS` — эпох читателя (по умолчанию 5, как на процессоре); `MX_LEAN=0` — не убирать состояния ступени
после её ответов (нужно 9 ГБ диска на ступень).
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
S216 = M5 + '/results/stage216'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
TAG = '-quick' if QUICK else ''
WORK = os.environ.get('MX_WORK') or BIG + '/work216' + TAG
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG + WORK, 'в путях MX_BIG и MX_WORK не должно быть пробелов'
import torch
DEVICE = os.environ.get('MX_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
RUNGS = (os.environ.get('MX_RUNGS') or ('256:89:2 256:356:1 512:356:1 512:890:1' if DEVICE != 'cpu' else '256:89:2')).split()
MB = int(os.environ.get('MX_LIBRARY_MB') or (90 if QUICK else 900))
MOST = max(int(r.split(':')[1]) for r in RUNGS)  # the most text a cell is taught on, MB
LIBRARY = 'enwik8' if MB == 90 and (QUICK or MOST <= 89) else 'enwik9'  # enwik9 begins with enwik8
READY = BIG + '/work213/vectors/counted-%05d.npz' % MB  # the dictionary the notebook floor_213 has counted
VECTORS = os.environ.get('MX_VECTORS') or (READY if os.path.exists(READY) and not QUICK else '')
print('ядер:', CORES, '| устройство:', DEVICE, '| ячейки:', ' '.join(RUNGS), '| словарь из', MB, 'МБ',
      '(готовый: %s)' % VECTORS if VECTORS else '(считается здесь)', '| библиотека:', LIBRARY)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), '| памяти видеокарты: %.1f ГБ' % (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
elif not os.environ.get('MX_RUNGS'):
    print('видеокарты нет: учится одна ступень, 256 единиц на 89 МБ текста (то, что процессор сделал в этапе 209)')
if QUICK:
    print('быстрый режим: первые 200 000 байт каждого текста, игрушечное обучение — числа не в счёт')
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_LIBRARY=BIG + '/' + LIBRARY, MX_LIBRARY_MB=str(MB), MX_SQUAD=BIG + '/squad',
           MX_MRQA=BIG + '/mrqa', MX_WORK=WORK, MX_TAKEN=M5 + '/colab/pointers/taken.jsonl', MX_RUNGS=' '.join(RUNGS),
           MX_CORES=str(CORES), MX_QUICK=str(QUICK), MX_DEVICE=DEVICE, MX_LEAN=os.environ.get('MX_LEAN') or '1')
if VECTORS:
    ENV['MX_VECTORS'] = VECTORS
LOG = BIG + '/grow216' + TAG + '.log'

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
считается словарь и на нём учатся ячейки; в быстром режиме enwik9 не нужен), SQuAD v1.1 — с сайта набора, пять чужих
наборов — проверочные файлы MRQA 2019. Каждый файл сверяется по sha256. Готовых сетей блокнот не скачивает: их в
устройстве нет.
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
## Словарь, ячейки и читатели

Один шаг делает всё (`results/stage216/grow216.sh`): тексты (школьные тексты SQuAD, вопросы людей в одиночку под
своей страницей, пять чужих наборов — проверочные тексты сверяются с текстами процессора байт в байт); словарь —
векторы слов, сосчитанные из библиотеки (`kind201.py vectors`); потом ступень за ступенью: школа ячейки на голом
тексте (`cell216.py teach`), ячейка читает тексты рядом со словарём (`cell216.py states`), школа читателя, ответы.
В конце — таблица рядом с числами процессора и строки правил. Если видеокарта откажет, шаг идёт на процессоре.
''')

code('''
stream(['bash', S216 + '/grow216.sh'], log=LOG)
''')

md('''
## Что ступени ответили

Десять вопросов SQuAD из половины для отбора (не тестовой): вопрос, ответ читателя каждой ступени, ответы людей.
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
random.Random(216).shuffle(asked)
for question, uuid in asked[:10]:
    print(question)
    for name in NAMES:
        print('  %-11s %r %s' % (name + ':', said[name][uuid], '— верно' if scores_of(said[name][uuid], gold[uuid])[0] else '— нет'))
    print('  люди: %s\\n' % '; '.join(repr(a) for a in dict.fromkeys(gold[uuid])))
''')

md('''
## Что прислать обратно

Строки `H:`, `G:`, `W:`, `T:`, `B:` и таблицу над ними из вывода шага (они же в конце журнала
`MX_BIG/grow216.log`), модель видеокарты и сколько шёл блокнот. Если шаг упал — последние строки его вывода и
журнал, который он назвал.

Что дальше, по README: если чтение растёт и с текстом, и с шириной и своя ячейка достаёт до готовой сети —
устройству не нужны чужие веса: язык лежит в словаре, сосчитанном из библиотеки, и в малой сети, выученной на
ней же за минуты, а знание — на страницах; следующий вопрос — где этот рост кончается. Если не растёт — потолок
ячейки на словах найден на первой же ступени, и рост надо искать в читателе (блокнот `floor_213`) или в чтении
вопроса и страницы вместе.
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/grow_216.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/grow_216.ipynb:', len(cells), 'cells,', sum(c['cell_type'] == 'code' for c in cells), 'of them code')
