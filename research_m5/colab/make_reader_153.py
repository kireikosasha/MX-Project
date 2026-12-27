"""Writes colab/reader_153.ipynb, the notebook of stage 153: the pointer line made again from public files (enwik8,
enwik9, SQuAD) with the library of the 900 MB of enwik9; the ready pointers read the real questions; on a graphics card
wider second readers are taught in the whole school, and a transformer over bytes of the same weight is taught as a
reference.  The kept cell of stage 124 and the ready pointers are in the repository (colab/cells/, colab/pointers/).

    python colab/make_reader_153.py        (from research_m5/)
"""
import json
import os
import re

S153 = 'results/stage153'
CELL = 'enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep'
assert os.path.exists('colab/cells/' + CELL)
for name in ('seek-squad.pt', 'again-squad.pt', 'taken.jsonl'):
    assert os.path.exists('colab/pointers/' + name), name
# the first reading the new readers stand on: the latest one the dev half liked that was put into the repository
# (stage 168, then stage 155, then stage 151), else seek-squad; its stage and the test half with the library of
# 8.12 GB (first5, taught with no hint of the place, was never read with that library)
FIRSTS = {
    'first5': dict(stage=168),
    'whole-6': dict(stage=155, written='19,3', bits='4,88'),
    'whole-3': dict(stage=151, written='17,4', bits='4,91'),
}
FIRST = next(n for n in ('first5', 'whole-6', 'whole-3', 'whole-1', 'seek-squad')
             if os.path.exists('colab/pointers/%s.pt' % n))
# the ready second readers, the latest first: the first reading under it, the stage, the weights of the reader, the
# test half with the library of 8.12 GB (written, bits, the first choice, bits to GPT-2 small after the school), the
# dev half with it, where the two readings were taught, what feeds the choice, a word on what the stage found, the
# stage whose rules the head of the notebook quotes
OLD_TAUGHT = 'первое чтение — в пяти школьных текстах, второе — в трёх'
OLD_FEEDS = 'школа выбор кормит, ширина читателя и качество\nвекторов слов — почти нет.'
DEVICES = {
    # stage 168: both readings taught from nothing in five school texts whose questions stand in a random order on
    # every page; read with the library of 900 MB only; the stages whose rules the head of the notebook quotes
    'shuf5': dict(first='first5', stage=168, weights=204706, rules=(168, 169, 170), nohint=1,
                  taught='оба чтения — с нуля в пяти школьных текстах, где вопросы каждой страницы стоят в случайном '
                         'порядке: первое — шесть раундов, второе — шесть эпох'),
    'five': dict(first='whole-6', stage=155, weights=204706, written='30,1', bits='4,32', choice='47,0', gap='0,08',
                 big='34,4 % и 3,88 бита', rules=155,
                 taught='первое чтение — шесть раундов по пяти школьным текстам, второе — во всех пяти',
                 feeds='новые страницы школы выбор кормят\n(этап 150), а больше той же школы — нет.',
                 word=' Этапы 154 и 155: ширина читателя, взгляд на слова вопроса, втрое больше эпох, вдвое больше '
                      'раундов первому чтению и все пять текстов второму оставили те же 30 % — всё лишнее уходит в '
                      'выученные страницы (там первый выбор верен у 61,5 %). Школа SQuAD исчерпана; нужны страницы, '
                      'которых устройство не видело.'),
    'wide-more': dict(first='whole-3', stage=154, weights=204706, written='29,9', bits='4,40', choice='44,7', gap='0,16',
                      big='32,2 % и 3,95 бита', rules=151, taught=OLD_TAUGHT, feeds=OLD_FEEDS,
                      word=' Форма второго читателя не решает (этап 154): взгляд на слова вопроса, вдвое большая '
                           'ширина и втрое больше эпох дали те же 30 % — на выученных страницах читатель пишет 40 %, '
                           'ему не хватает школы, а не размера.'),
    'again-more': dict(first='whole-3', stage=151, weights=92322, written='29,8', bits='4,38', choice='46,6', gap='0,14',
                       big='31,5 % и 3,93 бита', rules=151, taught=OLD_TAUGHT, feeds=OLD_FEEDS, word=''),
}
READY = next((n for n, d in DEVICES.items() if d['first'] == FIRST and os.path.exists('colab/pointers/%s.pt' % n)), '')
DEVICE = DEVICES.get(READY)
SECOND = READY or 'again-squad'
SECOND_WEIGHTS = DEVICE['weights'] if DEVICE else 92322
# a device taught with no hint of the place: the school of the notebook has no hint either (MX_NOHINT=0: as it is)
NOHINT = int(bool(DEVICE and DEVICE.get('nohint')))
# the device before it: the latest one with the numbers of the library of 8.12 GB (the rows of the first table)
BEFORE = next((n for n, d in DEVICES.items() if 'written' in d and os.path.exists('colab/pointers/%s.pt' % n)
               and os.path.exists('colab/pointers/%s.pt' % d['first'])), '')
# the judge: a second reader that only says whether a page holds the answer.  deed (stage 172) was taught in the
# layout of the deed on the first reading of the device itself; found (stage 158) stands on its own first reading.
# The words: silence with "none" above a half on the test half (the share answered, written among those, written
# answers lost of 369)
JUDGES = {
    'deed': dict(first='first5', stage=172, stages='этапы 169 и 172', answers='78', exact='77,8', among='29,8',
                 lost='16'),
    'found': dict(first='whole-6', stage=158, stages='этапы 158 и 169', answers='71', exact='70,9', among='31,7',
                  lost='27'),
}
JUDGE = next((n for n, j in JUDGES.items()
              if all(os.path.exists('colab/pointers/%s.pt' % m) for m in (n, j['first']))), '')
JUDGE_FIRST = JUDGES[JUDGE]['first'] if JUDGE else ''


def spaced(n):
    return format(n, ',').replace(',', ' ')


def weights_word(n):
    return 'вес' if n % 10 == 1 and n % 100 != 11 else 'веса' if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else 'весов'


def millions(n):
    return ('%.2f' % (n / 1e6)).replace('.', ',') + ' млн'


# its numbers on the dev half with the library of 900 MB, when the processor has measured them (decide153.py)
seen = re.search(r'^    "%s": \(\(([\d.]+), ([\d.]+)\), ' % READY, open(S153 + '/decide153.py').read(), re.M) if READY else None


def text_of(path):
    return open(path).read().strip() if os.path.exists(path) else ''


def rules_of(path):
    """The lines of the rules of a decision."""
    return '\n'.join(l for l in text_of(path).splitlines() if l.startswith('  ') and l[2:3].isupper() and ': ' in l[:6])


RULES = DEVICE['rules'] if DEVICE else 151
if isinstance(RULES, tuple) and JUDGE == 'deed':
    RULES += (172,)  # the judge of the notebook was taught there
if isinstance(RULES, tuple):
    TITLES = {168: 'Школа в раскладке дела', 169: 'Судья отдельно от читателя', 170: 'Правка страницы',
              172: 'Судья в раскладке дела'}
    whole = [(n, rules_of('results/stage%d/logs/decision.txt' % n)) for n in RULES]
    whole_md = '\n'.join('**%s на процессоре** (этап %d, `results/stage%d/logs/decision.txt`):\n\n```\n%s\n```\n' % (
        TITLES[n], n, n, r) for n, r in whole if r)
    RULES_WORD = 'the decisions of stages ' + ', '.join(str(n) for n, r in whole if r)
    whole = bool(whole_md)
    if whole:  # the lines were printed before the device of stage 168 became the ready one
        whole_md = ('В строках правил ниже `shuf5` и «the new device» — устройство блокнота, а `five` и «the ready '
                    'device» — прежнее устройство' + ('; `deed` — судья блокнота, `found` — прежний судья'
                                                      if JUDGE == 'deed' else '') + '.\n\n' + whole_md)
else:
    whole = rules_of('results/stage%d/logs/decision.txt' % RULES)
    whole_md = ('**Вся школа на процессоре** (этап %d, `results/stage%d/logs/decision.txt`):\n\n```\n' % (RULES, RULES)
                + whole + '\n```\n') if whole else ''
    RULES_WORD = 'the decision of stage %d' % RULES

def rows_of(first, name):
    d = DEVICES[name]
    return '''| первое чтение, вся школа (`%s`, этап %d) | 2,38 млн | %s %% | %s |
| оба чтения, вся школа (`%s`, этап %d) | %s | %s %% | %s |
''' % (first, FIRSTS[first]['stage'], FIRSTS[first]['written'], FIRSTS[first]['bits'],
       name, d['stage'], millions(1364441 + 1019842 + d['weights']), d['written'], d['bits'])


stages_word = judge_md = school_md = nohint_md = b3_word = ''
five_word = 'на процессоре в пяти текстах учился только `five`, этап 155'
if READY and NOHINT:
    assert BEFORE, 'the device before this one is not in the repository'
    H = DEVICES[BEFORE]
    stages_word = '; устройство, школа и судья — этапов 164–172'
    five_word = 'на процессоре в пяти текстах учились `five`, этап 155, и `shuf5`, этап 168'
    school_md = (' Вопросы каждой страницы школы стоят в случайном порядке — школа без подсказки места (этапы 164–168; '
                 '`MX_NOHINT=0` вернёт школу как есть).')
    b3_word = (' Число B3 — из школы как есть (этап 149); эталон, ученный без подсказки места, в этой раскладке '
               'пишет 37,0 % при 4,31 бита (этап 165).')
    nohint_md = (' `MX_NOHINT=0` — школа как есть, с вопросами страницы в том порядке, в каком их писали люди; у неё '
                 'своя рабочая папка и свои журналы.')
    if JUDGE and JUDGE_FIRST == FIRST:
        judge_md = '''
Рядом стоит **судья** (`colab/pointers/%s.pt`, %s): второй читатель того же размера на том же первом чтении
(`%s`), ученный в раскладке дела узнавать страницу без ответа. Он ничего не пишет, а говорит, отвечать ли по этой
странице; это ещё %s весов — устройство с судьёй весит %s.
''' % (JUDGE, JUDGES[JUDGE]['stages'], JUDGE_FIRST, millions(204706),
       millions(1364441 + 1019842 + SECOND_WEIGHTS + 204706))
    elif JUDGE:
        judge_md = '''
Рядом стоит **судья** (`colab/pointers/%s.pt`, %s): второй читатель того же размера на своём первом
чтении (`%s`), ученный узнавать страницу без ответа. Он ничего не пишет, а говорит, отвечать ли по этой странице;
вместе со своим первым чтением это ещё %s весов.
''' % (JUDGE, JUDGES[JUDGE]['stages'], JUDGE_FIRST, millions(1019842 + 204706))
    ready_rows = rows_of(H['first'], BEFORE)
    silence = ('''С отдельным судьёй устройство молчит там, где судья не видит на странице ответа: отвечает на %s %% вопросов
и пишет %s %% из них, теряя %s написанных ответов из 369 (%s). ''' % (
        JUDGES[JUDGE]['answers'], JUDGES[JUDGE]['among'], JUDGES[JUDGE]['lost'], JUDGES[JUDGE]['stages'])
               if JUDGE else '')
    ready_word = '''Это раскладка школы: на странице до пяти вопросов в том порядке, в каком их писали люди. После всей школы
от GPT-2 small прежнее устройство (`<OLD1>` и `<OLD2>`) отделяют <GAP> бита за ответ и 8 пунктов написанных при 2 % его
весов. Но этап 161 нашёл, что в такой раскладке место вопроса на странице подсказывает место ответа, и оба
читателя это выучили. В деле вопрос приходит один — и дальше всё меряется там, где подсказки нет.

**Устройство блокнота** — `<NEW1>` и `<NEW2>` (этап <STAGE>): <TAUGHT>.
Тестовая половина, библиотека 900 МБ, доля написанных ответов:

| кто | весов | вопрос один, страница дана | вопрос один, страница найдена поиском | раскладка школы |
|---|---|---|---|---|
| прежнее устройство (`<OLD1>`, `<OLD2>`) | 2,59 млн | 27,7 % | 22,3 % | 30,8 % |
| устройство блокнота (`<NEW1>`, `<NEW2>`) | <WEIGHTS> | **30,2 %** | **24,3 %** | 30,1 % |
| GPT-2 small после школы без подсказки места (этап 165) | 124 млн | 33,4 % | 24,7 % | 37,0 % |

На странице, которую нашёл поиск без весов, устройство стоит вплотную к GPT-2 small при 2 % его весов (0,4 пункта;
по парам ответов не различимо); там, где страница дана, эталон читает лучше на 3,2 пункта. <SILENCE>Знание лежит на странице: чужой ответ, вписанный в абзац вместо своего, устройство пишет в 0,93 случаев от своего
(27,9 % при 30,1 %; этап 170) — чаще, чем GPT-2 small (23,2 %), хотя страницу как есть тот читает лучше (33,0 %).'''
    for token, word in (('<OLD1>', H['first']), ('<OLD2>', BEFORE), ('<GAP>', H['gap']), ('<NEW1>', FIRST),
                        ('<NEW2>', READY), ('<STAGE>', str(DEVICE['stage'])), ('<TAUGHT>', DEVICE['taught']),
                        ('<WEIGHTS>', millions(1364441 + 1019842 + SECOND_WEIGHTS)), ('<SILENCE>', silence)):
        ready_word = ready_word.replace(token, word)
    ready_rule = ' Устройство блокнота (`%s` и `%s`, этап %d) читает ту же половину: ' % (FIRST, READY, DEVICE['stage']) + (
        'на процессоре с библиотекой 900 МБ — %s %% и %s бита, пределы те же.' % tuple(
            g.replace('.', ',') for g in seen.groups()) if seen else
        'с библиотекой 900 МБ на процессоре оно её ещё не читало.')
    ready_md = ('\n`%s` и `%s` (этап %d) учились с нуля в школе без подсказки места: %s. `%s` (этап %d) и `%s` '
                '(этап %d) — прежнее устройство, из школы как есть.' % (
                    FIRST, READY, DEVICE['stage'], DEVICE['taught'], H['first'], FIRSTS[H['first']]['stage'], BEFORE,
                    H['stage'])) + (' `%s` — судья (этап %d): на первом чтении `%s`.' % (
                        JUDGE, JUDGES[JUDGE]['stage'], JUDGE_FIRST) if JUDGE else '')
elif READY:
    ready_rows = rows_of(FIRST, READY)
    ready_word = '''После всей школы (%s) от GPT-2 small
устройство отделяют %s бита за ответ и 8 пунктов написанных при 2 %% его весов; GPT-2 при этом видел одну школу.
Разрыв сидит в выборе места: первый выбор верен у %s %% ответов; %s%s''' % (
        DEVICE['taught'], DEVICE['gap'], DEVICE['choice'], DEVICE['feeds'], DEVICE['word'])
    ready_rule = ' Готовое устройство (`%s` и `%s`, этап %d) читает ту же половину: ' % (FIRST, READY, DEVICE['stage']) + (
        'на процессоре с библиотекой 900 МБ — %s %% и %s бита, пределы те же.' % tuple(
            g.replace('.', ',') for g in seen.groups()) if seen else
        'с библиотекой 8,12 ГБ — %s; с библиотекой 900 МБ на процессоре оно ещё не читалось.' % DEVICE['big'])
    ready_md = ('\n`%s` (этап %d) и `%s` (этап %d) учились там же во всей школе: %s.' % (
        FIRST, FIRSTS[FIRST]['stage'], READY, DEVICE['stage'], DEVICE['taught']))
else:
    ready_rows = ''
    ready_word = '''Указатель проходит 92 % пути GPT-2 по битам, имея 2 % его весов, но читает хуже. Разрыв сидит в выборе места;
школа выбор кормит (первый выбор растёт на 3–6 пунктов за удвоение школы), ширина читателя и качество векторов слов —
почти нет.'''
    ready_rule = ''
    ready_md = ''

TRIPLE_BULLET = '''- **Тройка в деле (этапы 156–162, последний раздел).** На процессоре устройство прошло три проверки: поиск без
  весов находит абзац вопроса среди всех абзацев SQuAD для 73 % вопросов, и с найденной страницей устройство пишет
  24,3 % ответов (с данной — 30,8 %); чужой ответ, вписанный в абзац вместо своего, оно пишет в 0,94 случаев от
  своего — знание лежит на странице, а не в весах. Блокнот собирает эти тексты заново (вопрос в одиночку, найденная
  страница, правленая страница), устройство их читает, а GPT-2 small, доученный в одной школе, читает то же самое.
  Правила G, F, E — в README, этап 162. На процессоре (эталон учен в одной школе из пяти): в одиночку устройство
  пишет 27,7 % ответов, эталон 30,4 %; с найденной страницей — 24,3 % и 27,0 %; чужой ответ на правленой
  странице — 25,4 % и 20,3 %. Эталон, ученный в школе, где вопросы страницы стоят в случайном порядке (этап 165),
  в одиночку пишет 33,4 %, с найденной страницей 26,2 %, чужой ответ — 23,2 %.'''
if READY and NOHINT:
    TRIPLE_BULLET = '''- **Тройка в деле (этапы 156–172, последний раздел).** В деле вопрос приходит один, страницу находит поиск без
  весов, страницу могут править, а ответа на найденной странице может не быть. Блокнот собирает эти тексты заново,
  устройство их читает, GPT-2 small, доученный в той же школе, читает то же самое, а судья говорит, где молчать.
  На процессоре (эталон учен в одной школе из пяти): в одиночку устройство пишет 30,2 % ответов, эталон 33,4 %; на
  странице, найденной первой, — 24,3 % и 24,7 %; с молчанием по судье устройство отвечает на <ANSWERS> % вопросов и пишет
  <AMONG> % из них; чужой ответ, вписанный в абзац вместо своего, — 27,9 % и 23,2 %. Правила G, F, E названы в
  README в этапе 162 и печатаются теми же словами.'''
    for token, word in (('<ANSWERS>', JUDGES[JUDGE]['answers'] if JUDGE else '71'),
                        ('<AMONG>', JUDGES[JUDGE]['among'] if JUDGE else '31,7')):
        TRIPLE_BULLET = TRIPLE_BULLET.replace(token, word)

# the third reading (the stages 175-178): the device gives its answer as a run of the words of the page
SPAN_BULLET = ''
if READY and NOHINT:
    SPAN_BULLET = '''
- **Ответ отрезком страницы (этапы 175–178, последний раздел).** «Написан» значит только, что устройство идёт по
  байтам верного ответа; конца ответа оно не ставит. Третье чтение — ещё один малый читатель (0,34 млн весов) над
  тем же устройством — выдаёт ответ само: отрезок слов страницы. Мера — точное совпадение и F1 по правилам SQuAD
  против всех ответов людей. На процессоре (тестовая половина): 51,7 % и 61,0 % на своей странице, 39,6 % и 48,0 %
  на странице, найденной первой; GPT-2 small, который пишет ответ сам, — 54,2 % и 66,0 %, 40,4 % и 50,2 %. Правила
  A–G этапов 175 и 176 печатаются теми же словами; два правила — самого блокнота: H (повторились ли числа
  процессора) и K (помогают ли читатели побольше: `big`, `wide`, `long`). Читатель `free` не получает ничего от
  первого и второго чтения: с ним устройство — ячейка и третий читатель, 1,71 млн весов (этапы 177 и 179).'''

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# Указатель: от публичных файлов до ответов на вопросы людей — и эталон того же веса

Этап 153 (`research_m5/README.md`){stages_word}. Нужна видеокарта (хватит T4).

**Что это.** Устройство из трёх частей, {spaced(1364441 + 1019842 + SECOND_WEIGHTS)} весов на всё:

- **ячейка** этапа 124 — LSTM по байтам с памятью корпуса и **библиотекой**: чужой текст той же Википедии (900 МБ
  enwik9), сосчитанный без единого веса. 1 364 441 вес, `colab/cells/{CELL}`;
- **первое чтение** — указатель, который у каждого слова ищет по странице, откуда его можно списать (1 019 842 веса,
  `colab/pointers/{FIRST}.pt`);
- **второе чтение** — маленький читатель, который перечитывает найденное место ({spaced(SECOND_WEIGHTS)} {weights_word(SECOND_WEIGHTS)},
  `colab/pointers/{SECOND}.pt`).
{judge_md}
Ячейка учена только на enwik8; указатели — в «школе»: на абзацах обучающей части SQuAD с вопросами и ответами.{school_md}
Проверка — вопросы людей из проверочной части SQuAD (другие статьи), половина для отбора и тестовая половина.
**Мера:** ответ «написан», если устройство даёт каждому его байту вероятность больше половины; рядом — сколько бит
стоит ответ.

**Что получилось на процессоре** (тестовая половина, 1 521 ответ, библиотека 8,12 ГБ):

| кто | весов | написано | бит на ответ |
|---|---|---|---|
| ячейка одна | 1,36 млн | 0,1 % | 14,31 |
| первое чтение (`seek-squad`) | 2,38 млн | 16,4 % | 5,35 |
| оба чтения (`again-squad`) | 2,48 млн | 24,7 % | 5,02 |
{ready_rows}| GPT-2 small до школы | 124 млн | 0,3 % | 13,44 |
| GPT-2 small после той же школы | 124 млн | 37,7 % | 4,24 |

{ready_word}

{whole_md}
**Что проверяет блокнот** (правила названы в README до единого замера):

- **A — воспроизведение.** Вся цепочка от публичных файлов с библиотекой 900 МБ; готовые указатели на половине для
  отбора должны дать 26,5 % написанных и 4,46 бита (в пределах 0,5 пункта и 0,03 бита).{ready_rule}
- **B — второй читатель на видеокарте.** `r64-one` (форма этапа 148, одна школа), `r64-all` (он же во всех пяти
  школьных текстах; {five_word}), `r256-all` (256 ячеек в два слоя). B1: вся школа
  против одной; B2: ширина; B3: лучший против GPT-2 small после одной школы (37,7 % и 4,24 бита). Пороги — 4 пункта
  и 0,30 бита.{b3_word} B4: тот же читатель против GPT-2 small, доученного здесь же во всей школе (`tune153.py`, рецепт этапа
  149): дешевле ответ и больше написанных — «читает лучше эталона всей школы», дороже и меньше — «хуже», иначе —
  «смешанно».
- **C — эталон того же веса.** Трансформер по байтам, 2 504 000 весов, без памяти, библиотеки и поиска: учится с
  нуля на тех же 90 МБ и в тех же школьных текстах, читает те же вопросы той же мерой. C1: устройство пишет на 10
  пунктов больше и ответ дешевле на 0,50 бита — «на тот же вес читает вопросы заметно лучше». C2: тест enwik8
  против ячейки без библиотеки (1,1773).
- **D — цена для обычного чтения:** тест enwik8 с новым читателем против одного первого чтения.
{TRIPLE_BULLET}{SPAN_BULLET}

**Оговорки.** «На тот же вес» считает только веса: у устройства есть ещё сосчитанный текст (память корпуса — 12 ГБ на
диске, таблицы библиотеки), у трансформера его нет — это и сравнивается, но по объёму хранения устройство больше.
Эталон учится шесть проходов по 90 МБ (ячейка училась 33 эпохи); его кривая печатается. GPT-2 этапа 149 видел одну
школу, читатели блокнота — пять; поэтому блокнот сам доучивает GPT-2 small во всей школе (правило B4), рецептом
этапа 149 без подбора под большую школу. Одно зерно. На видеокарте этот блокнот до вас не запускался: программы проверены на
процессоре на малом размере.

**Что нужно.** Видеокарта с 15 ГБ памяти, около 12 ГБ памяти машины и около 35 ГБ диска (память корпуса — 12 ГБ,
enwik9 — 1 ГБ, состояния ячейки на восьми текстах — 10 ГБ, сохранённое первое чтение — 5 ГБ). Время — по грубой
оценке 5–7 часов на T4, и это оценка без единого прогона: процессор считает память корпуса, таблицы, признаки и
состояния (на двух ядрах — три-четыре часа), видеокарта в это время учит эталон (полтора-три часа; свою оценку он
печатает сам через двадцать шагов); потом читатели и чтения (около получаса) и GPT-2 small во всей школе (по
оценке полчаса–час; его веса, 0,5 ГБ, скачиваются с Hugging Face). `MX_BIG` — папка, где всё
остаётся (по умолчанию `/content/big153`; на подключённом диске нужно 35 ГБ свободного места): после обрыва сессии
готовые шаги не повторяются, обучение эталона продолжается с места остановки. `MX_QUICK=1` — проверка, что всё
запускается: библиотека 90 МБ, один новый школьный текст, 60 блоков на читателя, игрушечный эталон; числа не в счёт,
и тестовая половина вопросов в этом режиме не смотрится.
`MX_TEXTS` — сколько новых школьных текстов из четырёх (по умолчанию все), `MX_PASSES` — проходов эталона по 90 МБ
(по умолчанию 6), `MX_CORES` — сколько ядер занять (по умолчанию все). Потоки шагов ждут во сне
(`OMP_WAIT_POLICY=PASSIVE`, если не задано иное): эталон учится в фоне рядом с цепочкой, и потоки, ждущие в цикле,
при тесноте замедляли шаг в разы (проверка этапа 171).{nohint_md}
''')
code(f'''
import glob, hashlib, json, os, re, subprocess, sys, time, urllib.request, zipfile
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = int(os.environ.get('MX_QUICK') or 0)
NOHINT = int(os.environ.get('MX_NOHINT') or {NOHINT})
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S133, S153, S171 = M5 + '/results/stage133', M5 + '/results/stage153', M5 + '/results/stage171'
S178 = M5 + '/results/stage178'
BIG = os.environ.get('MX_BIG', ROOT + '/big153')
NH = '-nohint' if NOHINT else ''
TAG = ('-quick' if QUICK else '') + NH
WORK = BIG + '/work153' + TAG
os.makedirs(WORK, exist_ok=True)
assert ' ' not in BIG, 'в пути MX_BIG не должно быть пробелов'
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CORES = int(os.environ.get('MX_CORES') or os.cpu_count() or 2)
TEXTS = int(os.environ.get('MX_TEXTS') or (1 if QUICK else 4))
PASSES = float(os.environ.get('MX_PASSES') or 6)
FIRST = '{FIRST}'
print('ядер:', CORES, '| устройство:', DEVICE, '| новых школьных текстов:', TEXTS, '| первое чтение:', FIRST)
if DEVICE == 'cuda':
    print(torch.cuda.get_device_name(0), '| памяти видеокарты: %.1f ГБ' % (torch.cuda.get_device_properties(0).total_memory / 2 ** 30))
elif not QUICK:
    print('видеокарты нет: цепочка и воспроизведение (правило A) пройдут, читатели и эталон — нет')
if QUICK:
    print('быстрый режим: библиотека из 90 МБ enwik9, игрушечные обучения — числа не в счёт')
print('школа без подсказки места: вопросы каждой страницы школы стоят в случайном порядке' if NOHINT else
      'школа как есть: вопросы страницы стоят в том порядке, в каком их писали люди')
ENV = dict(os.environ, MX_ENWIK8=BIG + '/enwik8', MX_ENWIK9=BIG + '/enwik9', MX_SQUAD=BIG + '/squad', MX_WORK=WORK,
           MX_MEMORY=BIG + '/cache-standard', MX_KEEP=M5 + '/colab/cells/{CELL}',
           MX_TAKEN=M5 + '/colab/pointers/taken.jsonl', MX_SEEK=M5 + '/colab/pointers/seek-squad.pt',
           MX_AGAIN=M5 + '/colab/pointers/again-squad.pt', MX_FIRST=M5 + '/colab/pointers/' + FIRST + '.pt',
           MX_TEXTS=str(TEXTS), MX_CORES=str(CORES), MX_QUICK=str(QUICK), MX_DEVICE=DEVICE)
READY = '{READY}'
if READY:
    ENV['MX_READY'] = M5 + '/colab/pointers/' + READY + '.pt'
JUDGE = '{JUDGE}'
if JUDGE:
    ENV.update(MX_JUDGE=M5 + '/colab/pointers/' + JUDGE + '.pt', MX_JUDGE_FIRST=M5 + '/colab/pointers/{JUDGE_FIRST}.pt')
if QUICK:
    ENV.update(MX_BLOCKS='60', MX_EPOCHS='2')
# эталон учится в фоне рядом с шагами цепочки: потоки, которые ждут в цикле, при тесноте замедляют шаг в разы
ENV.setdefault('OMP_WAIT_POLICY', 'PASSIVE')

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

enwik8 и enwik9 — с сайта автора (Mahoney), SQuAD v1.1 — со страницы набора; sha256 проверяется, первые 100 МБ enwik9
должны совпасть с enwik8.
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
md(f'''
## Ячейка и готовые указатели

Веса из репозитория; они больше не меняются. Ячейка — этапа 124 (33 эпохи с библиотекой на 900 МБ, зерно 0).
`seek-squad` (этап 146) и `again-squad` (этап 148) учились на процессоре в школе этапа 145.{ready_md}
''')
code(f'''
POINTERS = [ENV['MX_KEEP'], ENV['MX_SEEK'], ENV['MX_AGAIN'], ENV['MX_FIRST']] + ([ENV['MX_READY']] if READY else [])
if JUDGE:
    POINTERS += [ENV['MX_JUDGE_FIRST'], ENV['MX_JUDGE']]
for path in dict.fromkeys(POINTERS):
    k = torch.load(path, weights_only=True, map_location='cpu')
    print('%-56s sha256 %s… чисел в файле: %d' % (os.path.basename(path), digest(path)[:16], sum(v.numel() for v in k['model'].values() if v.is_floating_point())))
''')
md('''
## Школьные тексты

`text145.py` и `text151.py` раскладывают абзацы SQuAD с вопросами по школьным текстам: каждый — enwik8, в котором
последние 5 МБ заменены страницами школы (абзац и до пяти его вопросов с ответами). В первом тексте мегабайт 90–91
заменён страницами проверочной части SQuAD — это вопросы, на которых всё меряется. Первый текст должен совпасть с
текстом этапа 145 байт в байт.
''')
code('''
stream(['bash', S153 + '/chain153.sh', 'texts'])
if NOHINT:
    stream([sys.executable, '-I', S153 + '/nohint153.py', '--school', WORK + '/school'])
SCHOOLS = [WORK + '/school/school8'] + sorted(glob.glob(WORK + '/school/school8-[2-9]'))
WANT, STAGE = (('8f3c5c0febd9f782b4aca7259d563c899f6a88584c64a48ae818e42b873d48e6', 164) if NOHINT else
               ('03991d261d00f250aefc0079c0ba12a5491b8bc1094ed05eeae9a34013820f14', 145))
same = digest(SCHOOLS[0]) == WANT
print('школьных текстов:', len(SCHOOLS), '| первый', ('совпал с текстом этапа %d' if same else 'НЕ совпал с текстом этапа %d') % STAGE)
assert same
''')
md('''
## Эталон того же веса начинает учиться

Трансформер по байтам (`bytes153.py`): 8 слоёв, ширина 160, 4 головы, контекст 2 048 байт — 2 504 000 весов. Учится
на видеокарте в фоне, пока процессор считает всё остальное: шесть проходов по 90 МБ enwik8, потом три прохода по
страницам школы пополам с простым текстом. Его журнал — `MX_BIG/bytes153.log`; после обрыва сессии обучение
продолжается с последнего сохранённого шага.
''')
code('''
BYTES_LOG = BIG + '/bytes153' + TAG + '.log'
BYTES_PID = ROOT + '/bytes153' + TAG + '.pid'
def bytes_done():
    path = WORK + '/bytes/bytes.json'
    return os.path.exists(path) and 'test_after' in json.load(open(path)) and os.path.exists(WORK + '/ll/bytes.enwik8-test.npy')
def bytes_alive():
    try:
        pid = int(open(BYTES_PID).read())
        os.kill(pid, 0)
        return b'bytes153.py' in open('/proc/%d/cmdline' % pid, 'rb').read()
    except (OSError, ValueError):
        return False
if bytes_done():
    print('эталон уже выучен и прочитан')
elif bytes_alive():
    print('эталон уже учится')
elif DEVICE == 'cuda' or QUICK:
    command = [sys.executable, S153 + '/bytes153.py', '--enwik8', BIG + '/enwik8', '--schools'] + SCHOOLS + [
        '--probes', WORK + '/school/school-probes.jsonl', '--work', WORK, '--passes', str(PASSES), '--device', DEVICE]
    if QUICK:
        command += ['--layers', '2', '--dim', '32', '--heads', '2', '--ctx', '128', '--batch', '8', '--steps', '60', '--evals', '2']
    job = subprocess.Popen(command, cwd=S153, stdout=open(BYTES_LOG, 'a'), stderr=subprocess.STDOUT, start_new_session=True)
    open(BYTES_PID, 'w').write(str(job.pid))
    print('эталон учится в фоне, журнал:', BYTES_LOG)
    for _ in range(36):  # his own estimate of the time comes after twenty steps
        time.sleep(5)
        text = open(BYTES_LOG, errors='replace').read()
        if 'steps left' in text or not bytes_alive():
            break
    print(text[-1500:])
    assert bytes_alive() or bytes_done(), 'эталон остановился: см. ' + BYTES_LOG
else:
    print('видеокарты нет — эталон не учится')
''')
md('''
## Память корпуса

Память 90 МБ обучения и признаки `valid` и теста считаются теми же программами, что при обучении ячейки
(`prepare133.py`); если в `MX_BIG` осталась папка `cache-standard` от прежних блокнотов, это уже есть.
''')
code('''
stream([sys.executable, S133 + '/prepare133.py', BIG + '/enwik8', BIG + '/cache-standard'], S133, BIG + '/prepare133.log')
''')
md('''
## Цепочка: библиотека, состояния ячейки, первое чтение

`chain153.sh` — программы прежних этапов без изменений: таблицы библиотеки по 900 МБ enwik9 для всех текстов одним
проходом; для каждого школьного текста — признаки из памяти корпуса и состояния ячейки на его страницах; состояния на
простом тексте; сохранённое первое чтение каждого текста; чтение вопросов готовыми указателями. Готовые шаги не
повторяются. Журналы — `MX_BIG/work153/logs/`.
''')
code('''
stream(['bash', S153 + '/chain153.sh'], log=BIG + '/chain153' + NH + '.log')
''')
md('''
## Воспроизведение: готовые указатели на половине для отбора

На процессоре с библиотекой 900 МБ: `seek-squad` — 18,5 % написанных и 4,86 бита, `again-squad` — 26,5 % и 4,46;
ячейка читает весь текст в 1,1323 бита на байт. Правило A само печатается в конце, вместе с остальными.
''')
code('''
DECIDE = [sys.executable, S153 + '/decide153.py', '--work', WORK, '--first', ENV['MX_FIRST'], '--seek', ENV['MX_SEEK'], '--again', ENV['MX_AGAIN']]
if READY:
    DECIDE += ['--ready', ENV['MX_READY']]
stream(DECIDE + ['--part', 'dev'], S153)
''')
md('''
## Эталон доучивается

Если трансформер ещё учится, блокнот ждёт его: читателям нужна память видеокарты.
''')
code('''
shown = 0
while bytes_alive():
    lines = open(BYTES_LOG, errors='replace').read().splitlines() if os.path.exists(BYTES_LOG) else []
    for line in lines[shown:]:
        print(line, flush=True)
    shown = len(lines)
    time.sleep(60)
if os.path.exists(BYTES_LOG):
    print('\\n'.join(open(BYTES_LOG, errors='replace').read().splitlines()[shown:]))
if DEVICE == 'cuda' or QUICK:
    assert bytes_done(), 'эталон не доучился: см. ' + BYTES_LOG + ' и запустите ячейку «Эталон того же веса начинает учиться» ещё раз'
''')
md('''
## Вторые читатели на видеокарте

`reader153.py` учит трёх читателей поверх первого чтения: `r64-one` — форма этапа 148 в одной школе, `r64-all` — он же
во всех школьных текстах, `r256-all` — 256 ячеек в два слоя. Эпоху каждого выбирает половина для отбора. Затем
каждый читает вопросы программой этапа 148 (`point148.py read`, на процессоре), а тот, кого половина для отбора
предпочтёт, — ещё и тест enwik8.
''')
code('''
if DEVICE == 'cuda' or QUICK:
    stream(['bash', S153 + '/readers153.sh'], log=BIG + '/readers153' + NH + '.log')
else:
    print('видеокарты нет — читатели не учатся')
''')
md('''
## Эталон во всей школе: GPT-2 small

GPT-2 small (124 млн весов) на процессоре видел одну школу из пяти (этап 149: 37,7 % и 4,24 бита). Здесь он
доучивается на выученных частях всех школьных текстов тем же рецептом (`tune153.py`: три эпохи, шаг 5e-5, каждый
токен каждой страницы) и читает те же вопросы той же мерой; эпоху выбирает половина для отбора. Веса `gpt2`
скачиваются с Hugging Face; `MX_GPT` — папка с файлами модели, если они уже есть.
''')
code('''
GPT_OUT, GPT_LOG = WORK + '/gpt153.jsonl', BIG + '/tune153' + TAG + '.log'
try:
    import transformers
    have = True
except ImportError:
    have = False
if os.path.exists(GPT_OUT) and os.path.exists(GPT_LOG) and re.search(r'TUNE153 \\S+ done', open(GPT_LOG).read()):
    print('GPT-2 small во всей школе уже выучен и прочитан')
elif have and (DEVICE == 'cuda' or QUICK):
    command = [sys.executable, S153 + '/tune153.py', '--model', os.environ.get('MX_GPT', 'gpt2'), '--schools'] + SCHOOLS + [
        '--probes', WORK + '/school/school-probes.jsonl', '--out', GPT_OUT, '--device', DEVICE]
    if QUICK:
        command += ['--pages', '40', '--first', '40', '--epochs', '1', '--part', 'dev']
    stream(command, S153, GPT_LOG)
else:
    print('нет видеокарты или библиотеки transformers — GPT-2 small во всей школе не учится')
''')
md('''
## Итог

Половина для отбора, затем тестовая половина и правила, названные в README до прогона. Текст итога остаётся в
`MX_BIG/decision153.txt` — его и стоит прислать.
''')
code('''
out = BIG + '/decision153' + TAG + '.txt'
if os.path.exists(out):
    os.remove(out)
stream(DECIDE + ['--part', 'dev'], S153, out)
if QUICK:
    print('\\nбыстрый режим: числа не в счёт; тестовая половина вопросов в быстром режиме не читается')
else:
    print()
    stream(DECIDE, S153, out)
''')
TRIPLE_NEW = '''
## Тройка в деле: поиск, чтение, правка, молчание — рядом с эталоном

Этапы 156–172. До сих пор страница была дана, и на ней стояло до пяти вопросов. В деле вопрос приходит один,
страницу находит поиск, страницу могут править, а ответа на найденной странице может не быть. `triple171.sh`
собирает четыре текста: каждый вопрос в одиночку на своей странице (`stage162/text162.py`); страницы, найденные
поиском без весов (BM25, `stage156/text156.py`); каждый вопрос в одиночку на странице, найденной для него первой
(`stage168/text168.py`); правленая страница — как есть, с чужим ответом и с выдуманной строкой
(`stage159/text159.py`). Ячейка с библиотекой читает их (ещё один проход по enwik9 ради таблиц), устройство пишет
ответы. GPT-2 small учится рецептом этапа 149 в первом школьном тексте (`stage162/tune162.py`) — в той же школе,
что устройство, — и читает те же ответы. Журнал и итог — `MX_BIG/triple171*.log`. Правила G (в одиночку), F
(найденная страница) и E (правка) названы в README в этапе 162 и печатаются теми же словами; найденную первой
страницу и молчание печатает `silence171.py` рядом с числами процессора. По оценке без прогона — два-три часа
сверх остального и ещё 1,5 ГБ диска на состояния четвёртого текста. В быстром режиме собирается только текст «в
одиночку», и правила не применяются.

Почему «в одиночку» — главное число. Этап 161 показал: на странице школы вопросы стоят в том порядке, в каком их
писали люди, — от начала абзаца к концу, — и число строк над вопросом подсказывает, где стоит ответ (связь места
вопроса с местом ответа — 0,6). Прежнее устройство эту примету выучило: вопросы, стоявшие в школе первыми, оно
писало в одиночку в 38,7 % случаев, пятые — в 19,6 %. Школа блокнота её не даёт: вопросы каждой страницы стоят в
случайном порядке (`nohint153.py`; `MX_NOHINT=0` вернёт школу как есть). Итог печатает долю по месту, которое
вопрос занимал в школе людей, — и у устройства, и у эталона.

Что вышло на процессоре (этапы 165 и 168–170; тестовая половина, библиотека 900 МБ; эталон учен в одной школе
из пяти, без подсказки места). Доля написанных ответов:

| где | устройство блокнота | прежнее устройство | GPT-2 small |
|---|---|---|---|
| вопрос один, страница дана | 30,2 % | 27,7 % | 33,4 % |
| вопрос один, страница найдена первой | 24,3 % | 22,3 % | 24,7 % |
| раскладка школы | 30,1 % | 30,8 % | 37,0 % |
| правленая страница: как есть | 30,1 % | 27,0 % | 33,0 % |
| правленая страница: чужой ответ | 27,9 % | 25,4 % | 23,2 % |
| правленая страница: выдуманная строка | 38,3 % | 33,8 % | 26,0 % |

Устройство, ученное без подсказки, читает вопрос в одиночку лучше прежнего (+2,5 пункта) и на найденной странице
тоже (+2,0), ничего не теряя в раскладке школы; вся прибавка — на вопросах, которые в школе людей стояли не
первыми. На найденной странице оно стоит вплотную к эталону (0,4 пункта при 2 % его весов; по парам ответов не
различимо). Знание лежит на странице: чужой ответ, вписанный в абзац вместо своего, устройство пишет в 0,93 случаев от своего
(27,9 % при 30,1 %; этап 170) — чаще, чем GPT-2 small (23,2 %), хотя страницу как есть тот читает лучше (33,0 %).

<SILENCE_SECTION>

Школа без учителя (этапы 163 и 167, на процессоре). Вопросы делает программа из самой библиотеки: предложение
одного абзаца с вынутым куском, а страница — другой абзац, найденный поиском, где тот же кусок стоит в других
словах. Второй читатель, ученный только на них, вопросы людей читает плохо: 8,3 % ответов против 18,9 % вовсе без
второго читателя. Но после такой школы ему хватает шестнадцатой части школьного текста (около 950 вопросов людей),
чтобы писать 25,2 % ответов; без неё те же 950 вопросов дают 20,6 %. С целым школьным текстом вопросов людей такая
школа читателя уже не поднимает (этап 167). В блокноте её нет.
'''
SILENCE_SECTION = {'deed': '''Молчание (этапы 169 и 172). Поиск находит страницу с ответом для 75,5 % вопросов; на остальных отвечать нечем.
Судья — второй читатель `deed` на том же первом чтении, что устройство: он учился в этапе 172 в раскладке дела
(вопрос школы один под абзацем, который нашёл поиск) узнавать страницу без ответа и говорит только, есть ли на
странице ответ. Если устройство молчит там, где вес «никому» у судьи больше половины, оно отвечает на 77,8 %
вопросов и пишет 29,8 % из них (из всех вопросов без судьи — 24,3 %); теряются 16 написанных ответов из 369, а из
страниц, на которых оно молчит, 61 % — без ответа. Сам читатель себе не судья: по своему весу «никому» он молчит
на 3 % вопросов. Из трёх найденных страниц судья выбирает немного: наименьший вес «никому» даёт +1,1 пункта, петля
по порядку поиска +1,25 при потолке +3,1 (правила этапа 172 сказали «немного»), поэтому устройство читает страницу,
найденную первой. Прежний судья `found` (этап 158) стоял на своём первом чтении `whole-6` — ещё 1,02 млн весов —
и при том же числе ответов молчал так же (31,7 % написанных против 31,9 %).''',
                   'found': '''Молчание (этап 169). Поиск находит страницу с ответом для 75,5 % вопросов; на остальных отвечать нечем. Судья —
второй читатель `found`, ученный в этапе 158 узнавать страницу без ответа, — говорит только, есть ли на странице
ответ. Если устройство молчит там, где вес «никому» у судьи больше половины, оно отвечает на 70,9 % вопросов и
пишет 31,7 % из них (из всех вопросов без судьи — 24,3 %); теряются 27 написанных ответов из 369. Сам читатель
себе не судья: по своему весу «никому» он молчит на 3 % вопросов. Выбирать из трёх найденных страниц по
наименьшему весу судья не умеет (+0,4 пункта при потолке +2,6 у прежнего устройства), поэтому устройство читает
страницу, найденную первой. Судья стоит на своём первом чтении (`whole-6`): на первом чтении устройства блокнота
он не учился.'''}
TRIPLE_NEW = TRIPLE_NEW.replace('<SILENCE_SECTION>', SILENCE_SECTION.get(JUDGE, ''))
md(TRIPLE_NEW if READY and NOHINT else '''
## Тройка в деле: поиск, чтение, правка — рядом с эталоном

Этапы 156–162. До сих пор страница была дана, и на ней стояло до пяти вопросов. В деле вопрос приходит один,
страницу находит поиск, а страницу могут править. `triple162.sh` собирает три текста: каждый вопрос в одиночку на
своей странице (`text162.py`); страница, найденная поиском без весов (BM25, `stage156/text156.py`); правленая
страница — как есть, с чужим ответом и с выдуманной строкой (`stage159/text159.py`). Ячейка с библиотекой читает их
(ещё один проход по enwik9 ради таблиц), готовое устройство пишет ответы. GPT-2 small учится рецептом этапа 149 в
одной школе (`tune162.py`) и читает те же ответы. Журнал и итог — `MX_BIG/triple162.log`; правила G (в одиночку),
F (найденная страница) и E (правка) названы в README до прогона. По оценке без прогона — около двух часов сверх
остального. В быстром режиме собирается только текст «в одиночку», и правила не применяются.

Число «в одиночку» здесь главное. Этап 161 показал: на странице школы вопросы стоят в том порядке, в каком их
писали люди, — от начала абзаца к концу, — и число строк над вопросом подсказывает, где стоит ответ (связь места
вопроса с местом ответа — 0,6). Устройство эту примету выучило, и все числа «как в школе» её включают. В одиночку
подсказки нет: на процессоре готовое устройство пишет 27,5 % ответов против 30,1 % на странице школы, причём
вопросы, стоявшие в школе первыми, — в 38,7 % случаев, а пятыми — в 19,6 %. Итог печатает долю по месту, которое
вопрос занимал в школе, — и у устройства, и у эталона. Школа блокнота та же, с подсказкой. Школа, где вопросы
страницы стоят в случайном порядке, проверена на процессоре: второму читателю устройства она даёт в одиночку +0,7
пункта (этап 164), эталону +3,0 (этап 165); устройство, ученное так целиком, — этап 166.

Что вышло на процессоре (этап 162; эталон учен в одной школе из пяти, тестовая половина). В раскладке школы
устройство пишет 30,8 % ответов, эталон 37,7 %. В одиночку — 27,7 % и 30,4 %; со страницей, найденной поиском, —
24,3 % и 27,0 %. Без вопросов над вопросом эталон теряет 7 пунктов, устройство 3: разрыв в раскладке дела вдвое
меньше, чем в раскладке школы (по обеим половинам 3,8 пункта вместо 6,8). Чужой ответ, вписанный в абзац,
устройство пишет чаще эталона (25,4 % против 20,3 %), выдуманную строку — тоже (33,8 % против 25,0 %). Оба
читателя учены раскладке школы, вопроса в одиночку в школе не видел ни один.

Поправка этапа 165. Эталон, ученный в школе с перемешанными вопросами страницы, в одиночку пишет 33,4 % ответов:
разрыв с устройством там 5,7 пункта, а не 2,8, и весь он на вопросах, стоявших в школе не первыми (24,6 % против
32,9 %). В раскладке школы такой эталон пишет 37,0 %, с найденной страницей 26,2 %; чужой ответ — 23,2 %,
выдуманную строку — 26,0 %. Эталон блокнота учится в школе как есть.

Школа без учителя (этап 163, на процессоре). Вопросы делает программа из самой библиотеки: предложение одного
абзаца с вынутым куском, а страница — другой абзац, найденный поиском, где тот же кусок стоит в других словах.
Второй читатель, ученный только на них, вопросы людей читает плохо: 8,3 % ответов против 18,9 % вовсе без второго
читателя. Но после такой школы ему хватает шестнадцатой части школьного текста (около 950 вопросов людей), чтобы
писать 25,2 % ответов; без неё те же 950 вопросов дают 20,6 %. В блокноте такой школы пока нет.
''')
code('''
TRIPLE_LOG = BIG + '/triple171' + TAG + '.log'
if not READY:
    print('готового второго читателя в репозитории нет — тройка не читается')
else:
    try:
        import transformers
        reference = DEVICE == 'cuda' or bool(QUICK)
    except ImportError:
        reference = False
    if not reference:
        print('нет видеокарты или библиотеки transformers — эталон не учится, устройство читает одно')
    ENV.update(MX_REFERENCE='1' if reference else '0', MX_GPT_PYTHON=sys.executable)
    stream(['bash', S171 + '/triple171.sh'], log=TRIPLE_LOG)
''')

if READY and NOHINT:
    md('''
## Ответ отрезком страницы: третье чтение — и эталон, который пишет сам

Этапы 175–178. Мера «ответ написан» спрашивает, идёт ли устройство по байтам верного ответа. Сам ответ оно при этом
не выдаёт: конца ответа оно не ставит (находка под этапом 172). Третье чтение выдаёт. Маленький читатель идёт в обе
стороны по словам страницы — кандидатам указателя, до 256 последних слов, — получает у каждого слова состояния
ячейки, числа поиска и веса, которые дали слову первое и второе чтение, и выбирает отрезок не длиннее 16 слов: где
ответ начинается и где кончается. Устройство под ним не меняется. Ответ сверяется по правилам SQuAD со всеми
ответами людей: точное совпадение и F1. Эталон мерится так же: GPT-2 small тройки получает страницу до места ответа
и пишет сам, до конца строки (`stage176/gen176.py`).

`span178.sh` собирает, что дают два чтения в местах ответов школьных текстов и текстов тройки (`stage175/span175.py
collect`), и учит читателей (`stage177/span177.py`, на видеокарте, если она есть): `span` идёт по словам (0,23 млн
весов), `look` ещё сравнивает каждое слово со словами вопроса (0,34 млн), `free` — это `look`, которому не даётся
ничего от первого и второго чтения: с ним устройство — ячейка и третий читатель, 1,71 млн весов, без указателей.
Только на видеокарте учатся четыре читателя побольше: `big` — `look` в 256 ячеек и два слоя (2,01 млн весов), `wide` —
`big`, которому от каждого слова даётся 256 чисел вместо 64 (3,04 млн), `long` — `wide`, ученный втрое дольше (15
эпох), `longfree` — `long` без двух чтений. Зачем они: на процессоре читатель недоучен — верный отрезок в школе после
пяти эпох стоит 2,59 бита и ещё дешевеет, — а читатель побольше учится на процессоре часами. Эпоху и читателя выбирает
половина для отбора вопросов в одиночку. Потом ответы, эталон и правила (`decide178.py`). Журнал —
`MX_BIG/span178*.log`.

**Что получилось на процессоре** (тестовая половина, 1 521 вопрос; устройство с `look` — 2,93 млн весов):

| | устройство | GPT-2 small, 124,4 млн весов |
|---|---|---|
| своя страница: точное совпадение / F1 | 51,7 % / 61,0 % | 54,2 % / 66,0 % |
| страница, найденная первой: точное совпадение / F1 | 39,6 % / 48,0 % | 40,4 % / 50,2 % |

Устройство шло по ответу в 30,2 % вопросов своей страницы, и почти на все из них (28,0 % вопросов) третье чтение
отвечает верно; ещё на 23,7 % — там, где устройство не шло. С молчанием по судье оно отвечает на 77,8 % вопросов
найденной страницы и верно в 47,8 % из них. По точному совпадению устройство и эталон в пределах трёх пунктов при
42-кратной разнице в весах; по F1 эталон впереди на 5 пунктов на своей странице и на 2 на найденной. Эталон учен в
одной школе из пяти, устройство — во всех пяти; в блокноте так же. Узкое место — начало ответа: ответ стоит среди
кандидатов в 96,6 % вопросов, а отрезок начат с верного слова в 46,9 %.

**Правила** (README, этапы 175–179; печатаются теми же словами). A: точное совпадение против доли ответов, по которым
устройство шло. B: F1 против чисел статьи SQuAD (скользящее окно 20,2 %, логистическая регрессия 51,0 %). C: найденная
страница против своей (порог 0,75). D: молчание по судье. V: `look` против `span`. E и F: устройство против эталона на
своей и на найденной странице (порог 3 пункта). G: ставит ли эталон конец. H: повторились ли числа процессора — точное
совпадение `span` и `look` на своей странице в пределах 2 пунктов от 51,0 и 51,7 %. K: лучший из `big`, `wide` и
`long` против лучшего из `span` и `look` на половине для отбора (порог 2 пункта). P, N, M: `free` против `look` —
обходится ли ответ без двух чтений: на половине для отбора (P, этап 177), на тестовой половине на своей странице (N) и
на найденной (M, этап 179); порог 2 пункта.

Чего ждать. `span` и `look` учатся из того же зерна на тех же текстах, что на процессоре; видеокарта складывает в
другом порядке, поэтому числа сойдутся не до знака, а в пределах одного-двух пунктов. `big`, `wide`, `long` и
`longfree` на процессоре не учились: что они дадут, неизвестно. Время — по оценке без прогона час–полтора на T4;
память видеокарты — около 7 ГБ под состояния ячейки шести текстов (если не хватит, они остаются в памяти машины; если
видеокарта подведёт читателя, он учится на процессоре — `span` и `look` на четырёх ядрах по два часа, читатели
побольше намного дольше). На видеокарте эти программы не запускались ни разу. В быстром режиме читатель видит 20
блоков за одну эпоху (`long` и `longfree` — за три), отвечает только половина для отбора, эталон пишет 40 ответов,
правила не применяются.
''')
    code('''
SPAN_LOG = BIG + '/span178' + TAG + '.log'
if not READY:
    print('готового второго читателя в репозитории нет — третье чтение не учится')
else:
    stream(['bash', S178 + '/span178.sh'], log=SPAN_LOG)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/reader_153.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/reader_153.ipynb:', len(cells), 'cells; the first reading is', FIRST, '; the ready second reader on it is',
      READY or 'none', '; with' if whole else '; without', RULES_WORD, '; the judge is', JUDGE or 'none',
      '; the school has no hint of the place' if NOHINT else '; the school is as it is')
