"""Writes colab/ladder_206.ipynb, the notebook of stage 206: a ladder of frozen nets under one reader.  The place of
the cell of the device is taken, one after another, by pre-trained nets that nobody taught to answer -- five BERTs
of 4 to 109 million weights and GPT-2 small -- and over the frozen states of each the reader of the device is
taught as blind was; each pair answers the questions of SQuAD and of five other sets.  Everything is done by
results/stage206/ladder206.sh; the notebook downloads the public files and runs it.

    python colab/make_ladder_206.py        (from research_m5/)
"""
import json
import os

assert os.path.exists('colab/pointers/taken.jsonl')
for name in ('ladder206.sh', 'enc206.py', 'decide206.py'):
    assert os.path.exists('results/stage206/' + name), name

# the pair of stage 205 on the processor (the smallest net), the test parts: written in when stage 205 is closed
TINY = dict(home=58.1, five=(41.0, 30.1, 6.2, 19.2, 25.1))  # dict(home=..., five=(re, nq, drop, hotpot, bio))
# for reading: the next rung on the processor (stage 207) and the same two nets taught whole (stages 184, 200)
MORE = (
    ('BERT-mini замороженный + читатель (этап 207, процессор)', '11,1 + 0,34 млн',
     dict(home=61.47, five=(44.37, 35.48, 9.89, 22.67, 26.77))),
    ('BERT-tiny, доученный целиком (этапы 184, 200)', '4,37 млн',
     dict(home=37.1, five=(23.0, 22.4, 3.6, 15.0, 14.4))),
    ('BERT-mini, доученный целиком (этапы 184, 200)', '11,1 млн',
     dict(home=63.0, five=(46.6, 36.2, 9.8, 30.1, 31.6))),
)


def row_of(label, weights, known):
    mid = sum(known['five']) / 5
    return '| %s | %s | %s | %s | %s | %s |' % (
        label, weights, ('%.1f' % known['home']).replace('.', ','),
        ' | '.join(('%.1f' % v).replace('.', ',') for v in known['five']), ('%.1f' % mid).replace('.', ','),
        ('%.2f' % (mid / known['home'])).replace('.', ','))

# the nets: the name of the folder, the repository of huggingface.co, its revision, the files with their sha256
BERT_VOCAB = '07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3'
NETS = (
    ('tiny', 'google/bert_uncased_L-2_H-128_A-2', '30b0a37ccaaa32f332884b96992754e246e48c5f', (
        ('config.json', '508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39'),
        ('vocab.txt', BERT_VOCAB),
        ('model.safetensors', '7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414'))),
    ('mini', 'google/bert_uncased_L-4_H-256_A-4', '387825ce42dbb39b87911cdf8e383ee3b25184f8', (
        ('config.json', '61716a972c73e9cc1d6f1165e27e577c1f4012a3cc480e431f427a78d5071ece'),
        ('vocab.txt', BERT_VOCAB),
        ('pytorch_model.bin', '01671831dfec6818302153919efbfd6ee4ad91dd9fba7f3649bdd6cb7b0f16e4'))),
    ('small', 'google/bert_uncased_L-4_H-512_A-8', '606e4d55252882ac25ba1f1d1a182075830f5a90', (
        ('config.json', 'd23d8ad174f01740a714aa596f0951d1fd9084d0185a28fbf2a1c8f3b8731b2c'),
        ('vocab.txt', BERT_VOCAB),
        ('pytorch_model.bin', 'a8c37082c47a788354dffd42a26fd83f81bde8bb3010b68b30b4d9506e3b7c28'))),
    ('medium', 'google/bert_uncased_L-8_H-512_A-8', '53b17ea0d90728ac770dfd13fcb3abdc75e4f4bf', (
        ('config.json', 'd8872edb22b21bca5c01615e08ac45a3ff03f25d5fe51269eb87456d6ede6479'),
        ('vocab.txt', BERT_VOCAB),
        ('pytorch_model.bin', 'b080a13c8bfa71acab7ade0384edf8cbbc555328cda87276345a1ec7b2141307'))),
    ('base', 'google/bert_uncased_L-12_H-768_A-12', 'cc478efa3482fefe275eb2733363db9713d499ef', (
        ('config.json', '887ee20f3594eacdd08318d1c096014389dca4672e3041892916abd17a80c90c'),
        ('vocab.txt', BERT_VOCAB),
        ('pytorch_model.bin', '874977abfe5eb5c3c1ce5156314da7ee75b00661556b94fc7167201860dd489a'))),
    ('gpt2', 'openai-community/gpt2', '607a30d783dfa663caf39e06633721c8d4cfcd7e', (
        ('config.json', '0daed7749b4f02b8f76240d5444551d7b08712dab4d0adb8239c56ba823bb7b4'),
        ('tokenizer.json', '8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6'),
        ('vocab.json', '196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783'),
        ('merges.txt', '1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'),
        ('model.safetensors', '248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707'))),
)
SETS = (('RelationExtraction', '845668398356208246605fa1f363de63b45848c946d56514edcc8d00d12530ea'),
        ('NaturalQuestionsShort', '2ba8b2181b520f81b49d62c0e4a23819f33d5dec0e8cf4a623edcda0feb73530'),
        ('DROP', '3f7b6b8131cd523d4451e98cf24adc53a92519763597261d28ae83f3920849ab'),
        ('HotpotQA', '43bb9291525d8b59229ba327b67cca42f0a9c23798c455f6fbe813e9979cca84'),
        ('BioASQ', 'd8f237baea33bd0f4a664ef37ccd893cc682fd9458383dc1d1b8eb4685bb9efc'))

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

if TINY:
    row = '\n'.join([row_of('BERT-tiny замороженный + читатель (этап 205, процессор)', '4,37 + 0,34 млн', TINY)]
                    + [row_of(*more) for more in MORE])
    known = ('Две нижние ступени лестницы процессор уже прошёл: BERT-tiny (этап 205) — её блокнот должен повторить\n'
             '(правило H) — и BERT-mini (этап 207) — её блокнот повторяет для чтения, без правила. Две последние\n'
             'строки — те же две сети, доученные целиком в той же школе (сеть читает вопрос и страницу вместе): по\n'
             'ним видно, чего стоит заморозка.')
else:
    row = '| BERT-tiny замороженный + читатель (этап 205, процессор) | 4,37 + 0,34 млн | этап стоит в очереди | | | | | | | |'
    known = ('Нижнюю ступень лестницы процессор проходит сам (этап 205, стоит в очереди); когда он закроется, его '
             'числа будут\nвписаны сюда и в `decide206.py`, и блокнот должен будет их повторить (правило H).')

md('''
# Лестница замороженных сетей под одним читателем

Этап 206 (`research_m5/README.md`). Нужна видеокарта (хватит T4); без неё блокнот идёт только с самой малой сетью.

**Вопрос.** Устройство этого репозитория — замороженная ячейка, которая умеет одно: читать (1,36 млн весов, язык), и
малый читатель поверх её состояний (0,34 млн), который выдаёт ответ отрезком страницы. Знание лежит на странице, а
не в весах. Дома, на вопросах SQuAD, устройство отвечает так же часто, как GPT-2 small, доученный целиком (56,1 %
против 54,2 %). На чужих вопросах — пять наборов MRQA, которых не было ни в какой школе, — реже: 24,2 % против
32,7 % (этап 188). Этапы 199–203 показали, что школой читателя и таблицами слов это не лечится: широту несёт то, что
прочла сеть под читателем. **Сколько языка в весах нужно, чтобы малый читатель читал чужое?**

Блокнот ставит на место ячейки готовые сети, которых никто не учил отвечать, одну за другой, и ничего в них не
меняет:

| сеть | весов | как читает |
|---|---|---|
| BERT-tiny | 4,37 млн | в обе стороны |
| BERT-mini | 11,1 млн | в обе стороны |
| BERT-small | 28,5 млн | в обе стороны |
| BERT-medium | 41,1 млн | в обе стороны |
| BERT-base | 108,9 млн | в обе стороны |
| GPT-2 small | 124,4 млн | в одну сторону, как ячейка |

Поверх замороженных состояний каждой учится тот же читатель, что у устройства (340 722 веса, та же школа SQuAD, то
же зерно, эпоха выбирается по половине вопросов для отбора), и пара отвечает на вопросы SQuAD и пяти чужих наборов.
Меняется только сеть под читателем.

**Как сеть читает.** Страница читается без вопросов под ней — как библиотека, прочитанная один раз (этап 182);
вопрос читается после своей страницы; ни одно слово не видит ответа, который стоит за вопросом. Для сетей, читающих
в обе стороны, текст для этого режется перед каждым вопросом и перед каждым ответом (`enc205.py`); GPT-2 читает
слева направо, и резать нечего. Слову достаются два последних слоя сети. Читатель устройства берёт 256 чисел на
слово: у BERT-tiny два слоя — это ровно 256 чисел, они идут как есть; у сетей шире числа приводятся к нулевому
среднему и единичному разбросу и поворачиваются к 256 главным направлениям (базис считается один раз на первом
школьном тексте). Сжатие может стоить широким сетям части того, что они несут, — это цена того, что читатель,
диск и память у всех ступеней одни.

**Числа процессора** — тестовые части, точное совпадение по правилам SQuAD; «доля» — середина пяти чужих наборов,
делённая на домашнее число:

| | весов | дома (SQuAD) | RelationExtraction | NaturalQuestions | DROP | HotpotQA | BioASQ | середина пяти | доля |
|---|---|---|---|---|---|---|---|---|---|
| устройство: ячейка + читатель (этапы 177, 188) | 1,36 + 0,34 млн | 56,1 | 39,2 | 28,9 | 6,1 | 18,6 | 28,0 | 24,2 | 0,43 |
| GPT-2 small, доученный целиком, пишет ответ сам (этапы 165, 188) | 124,4 млн | 54,2 | 57,3 | 27,5 | 12,2 | 33,6 | 33,0 | 32,7 | 0,60 |
ROW

KNOWN

**Правила** (названы в README до первого прогона; блокнот на видеокарте не шёл ни разу). Все — по тестовым частям,
точное совпадение:

- **H — повторение.** BERT-tiny с читателем на видеокарте против тех же двух чисел этапа 205 на процессоре (дома и
  середина пяти наборов): оба в пределах 2,0 пункта — «числа процессора повторились».
- **L — несут ли замороженные состояния широту.** Доля самой большой сети лестницы (BERT-base): 0,55 и больше —
  «несут»; 0,47 и меньше — «не несут»; иначе — «несут немного». У устройства 0,43, у эталона 0,60.
- **F — против устройства.** Середина пяти наборов у BERT-base с читателем против 24,2 % устройства: +3,0 пункта и
  больше — «чаще устройства»; −3,0 и меньше — «реже»; иначе — «так же часто».
- **S — растёт ли чтение чужого с размером сети.** Середина пяти наборов у BERT-base минус у BERT-tiny, делённая на
  число удвоений весов между ними (4,64): 1,5 пункта на удвоение и больше — «растёт»; 0,5 и меньше — «не растёт»;
  иначе — «растёт немного».
- **G — замороженный GPT-2 против доученного.** Середина пяти наборов у замороженного GPT-2 small с читателем против
  32,7 % у него же, доученного целиком: в пределах 3,0 пункта — «так же часто»; иначе «чаще» или «реже».

**Чего эти числа не скажут.** Сети лестницы отличаются не только размером: BERT читали больше текста, чем ячейка, в
обе стороны, кусками слов, а не байтами. Читатель один и одно зерно. Страница не видит вопроса — доученный целиком
BERT читает вопрос и страницу вместе и отвечает намного чаще (BERT-base на SQuAD — около 81 % по статье BERT); здесь
мерится другое: что несут состояния, сосчитанные один раз. Вопросов в тестовой половине SQuAD 1 521 (шум около
±2,5 пункта), в пяти наборах 5 833.

**Сколько это стоит.** Оценка, а не замер: полтора-три часа на T4. Тексты — около четверти часа на процессоре; сеть
читает восемь текстов по 5 МБ (BERT-base — около 40 минут, остальные — минуты); читатель каждой сети учится на
видеокарте (на процессоре это два часа, на видеокарте должны быть минуты). Диска нужно около 12 ГБ, памяти
видеокарты — около 7 ГБ под состояния шести текстов (если не хватит, они остаются в памяти машины). enwik9, память
корпуса и библиотека здесь не нужны. Сделанный шаг второй раз не делается: после обрыва запустите ячейки заново.

**Настройки** (переменные окружения, до первой ячейки): `MX_QUICK=1` — быстрый проход на первых 200 000 байт каждого
текста (числа не в счёт, тестовые части не читаются); `MX_NETS="tiny base gpt2"` — какие сети ставить (правила
читаются по тем, что есть); `MX_SPAN_EPOCHS` — эпох читателя (по умолчанию 5, как на процессоре).
'''.replace('ROW', row).replace('KNOWN', known))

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
S206 = M5 + '/results/stage206'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')  # the folder of the public files, shared with the other notebooks
TAG = '-quick' if QUICK else ''
WORK = os.environ.get('MX_WORK') or BIG + '/work206' + TAG
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG + WORK, 'в путях MX_BIG и MX_WORK не должно быть пробелов'
import torch
DEVICE = os.environ.get('MX_DEVICE') or ('cuda' if torch.cuda.is_available() else 'cpu')
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
NETS = (os.environ.get('MX_NETS') or ('tiny mini small medium base gpt2' if DEVICE != 'cpu' else 'tiny')).split()
print('ядер:', CORES, '| устройство:', DEVICE, '| сети:', ' '.join(NETS))
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0), '| памяти видеокарты: %.1f ГБ' % (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
elif not os.environ.get('MX_NETS'):
    print('видеокарты нет: на место ячейки ставится одна сеть, BERT-tiny (то, что процессор делает в этапе 205)')
if QUICK:
    print('быстрый режим: первые 200 000 байт каждого текста, игрушечное обучение — числа не в счёт')
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_SQUAD=BIG + '/squad', MX_MRQA=BIG + '/mrqa', MX_NETS_DIR=BIG + '/nets',
           MX_WORK=WORK, MX_TAKEN=M5 + '/colab/pointers/taken.jsonl', MX_NETS=' '.join(NETS), MX_CORES=str(CORES),
           MX_QUICK=str(QUICK), MX_DEVICE=DEVICE, MX_PY=os.environ.get('MX_PY') or sys.executable)
LOG = BIG + '/ladder206' + TAG + '.log'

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

enwik8 — с сайта Hutter Prize (в него вкладываются страницы; из его учебной части считаются частоты слов для
поиска), SQuAD v1.1 — с сайта набора, пять чужих наборов — проверочные файлы MRQA 2019, сети — с huggingface.co в
закреплённых ревизиях. Каждый файл сверяется по sha256.
''')

code('''
if not os.path.exists(f'{BIG}/enwik8'):
    urllib.request.urlretrieve('https://mattmahoney.net/dc/enwik8.zip', f'{BIG}/enwik8.zip')
    zipfile.ZipFile(f'{BIG}/enwik8.zip').extract('enwik8', BIG)
    os.remove(f'{BIG}/enwik8.zip')
assert digest(f'{BIG}/enwik8') == '2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8', 'enwik8 is not the file of the benchmark'
os.makedirs(f'{BIG}/squad', exist_ok=True)
for name, want in (('train-v1.1.json', '3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955'),
                   ('dev-v1.1.json', '95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9')):
    fetch('https://rajpurkar.github.io/SQuAD-explorer/dataset/' + name, f'{BIG}/squad/{name}', want, name)
os.makedirs(f'{BIG}/mrqa', exist_ok=True)
for name, want in SETS_HERE:
    fetch(f'https://s3.us-east-2.amazonaws.com/mrqa/release/v2/dev/{name}.jsonl.gz', f'{BIG}/mrqa/{name}.jsonl.gz', want, name)
HUB = NETS_HERE
for net in NETS:
    assert net in HUB, 'сети %s здесь нет: %s' % (net, ' '.join(HUB))
    repo, revision, files = HUB[net]
    os.makedirs(f'{BIG}/nets/{net}', exist_ok=True)
    for name, want in files:
        fetch(f'https://huggingface.co/{repo}/resolve/{revision}/{name}', f'{BIG}/nets/{net}/{name}', want, net + ' ' + name)
print('enwik8, SQuAD v1.1, пять наборов MRQA и сети проверены:', ' '.join(NETS))
'''.replace('SETS_HERE', repr(SETS)).replace('NETS_HERE', '{\n' + ''.join(
    '    %r: (%r, %r, (\n%s)),\n' % (name, repo, revision, ''.join('        (%r, %r),\n' % f for f in files))
    for name, repo, revision, files in NETS) + '}'))

md('''
## Лестница

Один шаг делает всё (`results/stage206/ladder206.sh`): тексты (школьные тексты SQuAD, вопросы людей в одиночку под
своей страницей, пять чужих наборов — проверочные тексты сверяются с текстами процессора байт в байт), потом сеть за
сетью: состояния сети на школьных текстах, читатель поверх них, состояния на проверочных текстах, ответы. В конце —
таблица рядом с числами процессора и строки правил. Если видеокарта откажет, шаг идёт на процессоре.
''')

code('''
stream(['bash', S206 + '/ladder206.sh'], log=LOG)
''')

md('''
## Что пары ответили

Десять чужих вопросов из части для отбора (не тестовой): вопрос, ответ каждой пары, ответы людей.
''')

code('''
sys.path.insert(0, M5 + '/results/stage175')
from span175 import scores_of
gold = json.load(open(WORK + '/other/gold.json'))
said = {net: {} for net in NETS}
for net in NETS:
    for text in ('o1', 'o2'):
        for line in open(f'{WORK}/nets/{net}/answers/reader.{text}.jsonl'):
            r = json.loads(line)
            said[net][r['uuid']] = r['answer']
asked = []
for n in (1, 2):
    with open(f'{WORK}/other/other8-{n}', 'rb') as f:
        f.seek(95 * 10 ** 6)
        page = f.read(5 * 10 ** 6)
    for line in open(f'{WORK}/other/other-probes-{n}.jsonl'):
        p = json.loads(line)
        if p['part'] == 'dev' and all(p['uuid'] in said[net] for net in NETS):
            question = page[page.rfind(b'\\n', 0, p['at']) + 1:p['at']].decode('utf-8', 'replace').strip()
            asked.append((p['cond'], question, p['uuid']))
random.Random(206).shuffle(asked)
for cond, question, uuid in asked[:10]:
    print('[%s] %s' % (cond, question))
    for net in NETS:
        print('  %-7s %r %s' % (net + ':', said[net][uuid], '— верно' if scores_of(said[net][uuid], gold[uuid])[0] else '— нет'))
    print('  люди: %s\\n' % '; '.join(repr(a) for a in dict.fromkeys(gold[uuid])))
''')

md('''
## Что прислать обратно

Строки `H:`, `L:`, `F:`, `S:`, `G:` и таблицу над ними из вывода шага лестницы (они же в конце журнала
`MX_BIG/ladder206.log`), модель видеокарты и сколько шёл блокнот. Если шаг упал — последние строки его вывода и
журнал, который он назвал.

Что дальше, по README: если состояния больших сетей несут широту, а малых нет, — следующий вопрос в том, сколько
текста должна прочесть ячейка этого репозитория (она читала 90 МБ) и какой ширины ей быть (этапы 186, 204); если не
несут и у BERT-base — широта живёт не в состояниях, сосчитанных один раз, а в чтении вопроса и страницы вместе
(этапы 184, 200).
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/ladder_206.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/ladder_206.ipynb:', len(cells), 'cells,', sum(c['cell_type'] == 'code' for c in cells), 'of them code')
