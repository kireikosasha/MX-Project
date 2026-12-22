"""Writes colab/enwik8_133.ipynb, the notebook of stages 131, 133 and 134: the library grows, the reader is not taught
again.  The kept cell of stage 124 (dm-256 with a second LSTM, 1.36 M weights, taught with the foreign memory of 900 MB)
is in the repository (colab/cells/); the notebook counts the library from public files -- enwik9 and the Wikipedia dump
of 30 November 2006 without the pages that repeat enwik8 -- and reads the standard enwik8 test with the library at
several sizes.  Nothing is taught, a graphics card is not needed.

    python colab/make_enwik8_133.py        (from research_m5/)
"""
import json
import os

S131, S133, S134 = 'results/stage131', 'results/stage133', 'results/stage134'
CELL = 'enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep'
assert os.path.exists('colab/cells/' + CELL)


def text_of(path):
    return open(path).read().strip() if os.path.exists(path) else ''


swap = text_of(S133 + '/logs/decision.txt')
assert 'A: knowledge is added without teaching again' in swap, swap
law = text_of(S134 + '/logs/decision.txt')
law_md = ('**Закон «биты против размера библиотеки»** (этап 134, `results/stage134/logs/decision.txt`):\n\n```\n'
          + law + '\n```\n') if law else ''

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md(f'''
# enwik8: библиотека растёт, читатель не переучивается

Этапы 131, 133 и 134 (`research_m5/README.md`). Здесь ничего не учится и видеокарта не нужна.

**Что это.** Ячейка этапа 124: LSTM по байтам и вторая LSTM на каждом байте (dm-256, 1 364 441 вес), память корпуса на
90 МБ, память статьи, стек парных знаков — и **энциклопедия**: чужой текст той же Википедии, сосчитанный без единого
веса (какие байты шли после контекстов в 8, 12, 16, 24 и 32 байта). Ячейка выучена с энциклопедией на 900 МБ (enwik9
после enwik8) и на стандартном тесте enwik8 даёт 1,0926 бита на байт. Её веса лежат в репозитории:
`colab/cells/{CELL}` (5,5 МБ).

**Что проверяется.** Знание лежит в таблицах, а не в весах, — значит, его можно добавить текстом, не трогая веса.
Блокнот считает библиотеку заново из публичных файлов и читает тест той же ячейкой с библиотекой разного размера:
900 МБ enwik9, затем ещё 7,2 ГБ страниц выгрузки Википедии от 30 ноября 2006 года, которых нет в enwik9 (всего 8,12 ГБ).
Меняется только папка таблиц.

**Что получилось на процессоре** (`results/stage133/logs/decision.txt`):

```
{swap}
```

{law_md}
Стандартный тест: **1,0306** с библиотекой 8,12 ГБ против 1,0926 с 900 МБ, веса те же. Опубликованные числа на этом
тесте (внутри правил enwik8): Transformer-XL из 12 слоёв (41 млн весов) — 1,06; из 18 слоёв (88 млн) — 1,03; из 24
слоёв (277 млн) — 0,99. **Это число — вне правил enwik8**: по ним модель видит только первые 90 МБ, а библиотека — чужой
текст. Оно отвечает на другой вопрос: чего стоит сосчитанный текст против весов.

**Чистка библиотеки.** Страницы ноябрьской выгрузки отбираются по номеру (больше последнего номера enwik9), но номер
страницы не вечен: после удаления и восстановления страница получает новый, и поздние версии 514 страниц enwik8 стояли
бы в библиотеке под прежними названиями. Поэтому из новых страниц убираются все с названием страницы enwik9 и все, в
которых есть дословный кусок enwik8 от 320 байт (`pages131.py`, `clean131.py`; 12 256 страниц, 0,91 % текста). История
находки — README, этап 131, «Утечка».

**Названо до прогона.**

- **Воспроизведено**, если тест с 900 МБ — 1,0926 ± 0,0005 и с 8,12 ГБ — 1,0306 ± 0,0005 (другая машина складывает
  числа чуть иначе).
- **Широкая ячейка** — если в `MX_BIG` лежат веса dm-2048 со вторым слоем из блокнота `colab/enwik8_124.ipynb`
  (видеокарта, 33 эпохи с 900 МБ), блокнот читает тест и ею: **широкий читатель добавляет поверх большой
  библиотеки**, если её тест с 8,12 ГБ хотя бы на 2 % ниже 1,0306 (1,0100 и ниже); иначе — не добавляет. На
  процессоре это не считалось.

**Что нужно.** Около 35 ГБ диска (память корпуса — 12 ГБ, enwik9 — 1 ГБ, выгрузка — 2 ГБ и её новые страницы — 7,3 ГБ
дважды на время чистки) и около 12 ГБ памяти. Время на двух ядрах — по грубой оценке 6–8 часов: память корпуса,
проход по enwik9, скачивание и разбор выгрузки, чистка, проход по новым страницам, чтения. `MX_BIG` — папка на
подключённом диске: всё сосчитанное остаётся там, после обрыва сессии готовые шаги не повторяются. `MX_QUICK=1` —
библиотека из первых 90 МБ enwik9 и одно чтение теста: проверить, что всё запускается (число должно совпасть с точкой
«90 МБ» этапа 134); выгрузка не скачивается. `MX_QUICK=2` — то же и ещё первые 300 МБ новых страниц выгрузки со всеми
шагами чистки: проверка всей цепочки (числа не в счёт). `MX_DUMP` — путь к уже скачанной выгрузке.
''')
code('''
import os, subprocess, sys, glob, re
ROOT = os.environ.get('MX_ROOT', '/content')
QUICK = int(os.environ.get('MX_QUICK') or 0)
if os.path.exists(ROOT + '/MX-Project'):
    if not os.environ.get('MX_NO_PULL'):
        subprocess.run(['git', '-C', ROOT + '/MX-Project', 'pull', '-q'])
else:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/kireikosasha/MX-Project', ROOT + '/MX-Project'], check=True)
M5 = ROOT + '/MX-Project/research_m5'
S131, S133, S134 = (M5 + '/results/stage%d' % n for n in (131, 133, 134))
BIG = os.environ.get('MX_BIG', ROOT + '/big114')
os.makedirs(BIG, exist_ok=True)
import torch
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
CORES = os.cpu_count() or 2
os.environ['OMP_NUM_THREADS'] = str(CORES)
print('ядер:', CORES, '| устройство:', DEVICE)
if QUICK:
    print('быстрый режим: библиотека из 90 МБ enwik9' + (' и 300 МБ новых страниц' if QUICK == 2 else '') + ' — вывод не в счёт')

def run(command, cwd, log=None):
    """One step; its output goes to a log in MX_BIG when a log is named."""
    out = open(log, 'a') if log else None
    code = subprocess.call(command, cwd=cwd, stdout=out, stderr=subprocess.STDOUT if out else None)
    assert code == 0, (command, log)
''')
md('''
## Что посчитано на процессоре

Решения этапов 131, 133 и 134, как их напечатали правила, названные до прогонов.
''')
code('''
for path in (S131 + '/logs/decision.txt', S133 + '/logs/decision.txt', S134 + '/logs/decision.txt'):
    if os.path.exists(path):
        print(path[len(M5) + 1:])
        print(open(path).read())
''')
md('''
## enwik8, enwik9 и память корпуса

Оба файла скачиваются с сайта автора (Mahoney); sha256 проверяется, и первые 100 МБ enwik9 должны совпасть с enwik8.
Память корпуса (все 90 МБ обучения) и признаки `valid` и теста считаются один раз, теми же программами, что при обучении
ячейки (`prepare133.py`); если папка `MX_BIG` осталась от блокнотов этапов 114, 116 или 124, это уже есть.
''')
code('''
import hashlib, urllib.request, zipfile
def digest(path, kind='sha256'):
    h = hashlib.new(kind)
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()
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
CACHE = f'{BIG}/cache-standard'
run([sys.executable, S133 + '/prepare133.py', f'{BIG}/enwik8', CACHE], S133)
''')
md(f'''
## Ячейка

Веса из репозитория: `colab/cells/{CELL}` — ячейка этапа 124, как она осталась после 33 эпох с энциклопедией на 900 МБ
(зерно 0). Больше она не меняется.
''')
code(f'''
KEEP = M5 + '/colab/cells/{CELL}'
k = torch.load(KEEP, weights_only=True, map_location='cpu')
print('sha256', digest(KEEP))
print('весов:', sum(v.numel() for v in k['model'].values() if v.is_floating_point()), '| выучена с:', k['foreign'], '| порядки:', k['orders'])
''')
md('''
## Библиотека из enwik9

`library133.py` (счёт — как в `stage134/build134.py`): по enwik9 после первых 100 МБ считается, какие байты шли за
контекстами, которые спрашивают `valid` и тест. Ячейке, которую только читают, другие контексты не нужны, а для этих
счёты те же, что в полной таблице этапа 123, — поэтому таблицы маленькие. Счёты сохраняются на 90, 270 и 900 МБ
текста. По одному процессу на порядок (или на группу порядков, если ядер мало).
''')
code('''
TABLES = f'{BIG}/tables133' + ('-quick' if QUICK else '')
GROUPS = [[32], [24], [16], [12], [8]] if CORES >= 4 else [[32, 24, 16], [12, 8]]
def count(tag, options):
    """The library counted by several processes, each with some of the orders; done once."""
    if os.path.exists(f'{TABLES}/{tag}.done'):
        return
    os.makedirs(TABLES, exist_ok=True)
    jobs = []
    for g in GROUPS:
        out = open(f'{BIG}/library133-{tag}-{g[0]}.log', 'w')
        jobs.append(subprocess.Popen([sys.executable, S133 + '/library133.py', '--enwik8', f'{BIG}/enwik8', '--out', TABLES,
                                      '--orders'] + [str(k) for k in g] + options, cwd=S133, stdout=out,
                                     stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1')))
    assert not any(j.wait() for j in jobs), 'см. ' + f'{BIG}/library133-{tag}-*.log'
    open(f'{TABLES}/{tag}.done', 'w').close()
count('enwik9', ['--enwik9', f'{BIG}/enwik9', '--sizes'] + (['90', '--last', '90'] if QUICK else ['90', '270']))
def sizes():
    """The folders of tables there are, with the bytes of foreign text each was counted over."""
    found = [(int(open(f + '/bytes.txt').read()), f) for f in glob.glob(f'{TABLES}/size-*') if os.path.exists(f + '/bytes.txt')]
    return sorted(found)
for n, f in sizes():
    print('%8.1f МБ  %s' % (n / 1e6, os.path.basename(f)))
''')
md('''
## Тест с библиотекой из enwik9

Та же ячейка читает стандартный тест (последние 5 МБ enwik8) с каждой из таблиц. С 900 МБ должно получиться 1,0926 —
число, с которым ячейка вышла из обучения (этап 124).
''')
code('''
READ = {}
def read(folders, keep=None, device='cpu'):
    """The standard test read by a kept cell with each folder of tables; the bits by the bytes of foreign text."""
    todo = [f for n, f in folders if (keep or KEEP, n) not in READ]
    if not todo:
        return
    log = f'{BIG}/read133.log'
    run([sys.executable, S133 + '/read133.py', '--enwik8', f'{BIG}/enwik8', '--split', 'test', '--cache', CACHE,
         '--keep', keep or KEEP, '--device', device, '--foreign'] + todo, S133, log)
    names = {os.path.basename(f): n for n, f in folders}
    for line in open(log, errors='replace'):
        m = re.search(r'READ133 (\\S+) \\(\\d+ weights\\) read with (\\S+): test ([0-9.]+)', line)
        if m and m.group(2) in names and m.group(1) == os.path.basename(keep or KEEP):
            READ[keep or KEEP, names[m.group(2)]] = float(m.group(3))
read(sizes())
for n, f in sizes():
    print('%8.1f МБ чужого текста: тест %.4f' % (n / 1e6, READ[KEEP, n]))
if QUICK:
    path = S134 + '/logs/swap134-test.log'
    for line in open(path, errors='replace') if os.path.exists(path) else []:
        if 'read with size-00090:' in line:
            print('на процессоре (этап 134):', line.strip())
''')
md('''
## Новые страницы: выгрузка ноября 2006 года

Выгрузка `enwiki-20061130-pages-articles.xml.bz2` скачивается с archive.org (2,04 ГБ, sha1 проверяется). Из неё
берутся страницы с номером больше 326490 — последнего в enwik9 (`extract131.py`, 7,28 ГБ). Затем чистка: какие из новых
страниц носят название страницы enwik9 или держат дословный кусок enwik8 от 320 байт (`pages131.py`), и текст без них
(`clean131.py`, 7,22 ГБ). С `MX_QUICK=1` этот шаг пропускается, с `MX_QUICK=2` берутся первые 300 МБ новых страниц.
''')
code('''
MORE = f'{BIG}/more-clean' + ('-quick' if QUICK else '') + '.xml'
if QUICK != 1 and not os.path.exists(MORE + '.done'):
    DUMP = os.environ.get('MX_DUMP', f'{BIG}/enwiki-20061130-pages-articles.xml.bz2')
    URL = 'https://archive.org/download/enwiki-20061130-pages-articles.xml/enwiki-20061130-pages-articles.xml.bz2'
    for attempt in range(40):
        if os.path.exists(DUMP) and os.path.getsize(DUMP) == 2044731931:
            break
        subprocess.call(['curl', '-sS', '-L', '-C', '-', '--retry', '5', '--retry-delay', '10', '-o', DUMP, URL])
    assert digest(DUMP, 'sha1') == 'bbd9cebbc7012af2dbe80a0696448069fbc705ce', 'not the dump of 30 November 2006'
    RAW, PAGES = f'{BIG}/more.xml', f'{BIG}/pages131' + ('-quick' if QUICK else '')
    run([sys.executable, S131 + '/extract131.py', '--dump', DUMP, '--after', '326490', '--out', RAW]
        + (['--limit', '300'] if QUICK else []), S131, f'{BIG}/extract131.log')
    common = [sys.executable, S131 + '/pages131.py', '--enwik8', f'{BIG}/enwik8', '--more', RAW, '--out', PAGES]
    run(common + ['--enwik9', f'{BIG}/enwik9', '--index'], S131, f'{BIG}/pages131.log')
    PARTS = 4 if CORES >= 4 else 2
    jobs = [subprocess.Popen(common + ['--part', str(i), '--of', str(PARTS)], cwd=S131,
                             stdout=open(f'{BIG}/pages131-part{i}.log', 'w'), stderr=subprocess.STDOUT,
                             env=dict(os.environ, OMP_NUM_THREADS='1')) for i in range(PARTS)]
    assert not any(j.wait() for j in jobs), 'см. ' + f'{BIG}/pages131-part*.log'
    run(common + ['--of', str(PARTS), '--join'], S131, f'{BIG}/pages131.log')
    run([sys.executable, S131 + '/clean131.py', '--more', RAW, '--pages', PAGES, '--out', MORE], S131,
        f'{BIG}/clean131.log')
    print(open(f'{BIG}/clean131.log').read().strip())
    os.remove(RAW)
    open(MORE + '.done', 'w').close()
''')
md('''
## Библиотека с новыми страницами

Счёт продолжается с таблиц на 900 МБ: к ним досчитываются новые страницы, счёты сохраняются на 1,8, 2,7 и 4,5 ГБ и на
всём тексте (8,12 ГБ).
''')
code('''
if QUICK != 1:
    start = sizes()[-1][1] if QUICK else [f for n, f in sizes() if n == 900 * 10 ** 6][0]
    count('more', ['--more', MORE, '--resume', start, '--sizes'] + ([] if QUICK else ['1800', '2700', '4500']))
    for n, f in sizes():
        print('%8.1f МБ  %s' % (n / 1e6, os.path.basename(f)))
''')
md('''
## Итог: тест против размера библиотеки

Одна и та же ячейка, одни и те же веса; меняется только папка таблиц.
''')
code('''
if not QUICK:
    read(sizes())
    table = [(n, READ[KEEP, n]) for n, f in sizes()]
    base = dict(table)[900 * 10 ** 6]
    for n, bits in table:
        print('%8.1f МБ чужого текста: тест %.4f  (%+.2f %% к 900 МБ)' % (n / 1e6, bits, 100 * (bits / base - 1)))
    whole = table[-1][1]
    ok = abs(base - 1.0926) <= 0.0005 and abs(whole - 1.0306) <= 0.0005
    print('воспроизведено' if ok else 'не воспроизведено', '(на процессоре: 1,0926 с 900 МБ и 1,0306 с 8,12 ГБ)')
    print('к Transformer-XL из 12 слоёв (41 млн весов, 1,06): %+.2f %%; из 18 слоёв (88 млн, 1,03): %+.2f %%; '
          'из 24 слоёв (277 млн, 0,99): %+.2f %%' % tuple(100 * (whole / x - 1) for x in (1.06, 1.03, 0.99)))
    print('вне правил enwik8: библиотека — чужой текст')
elif QUICK == 2:
    read(sizes())
    for n, f in sizes():
        print('%8.1f МБ чужого текста: тест %.4f' % (n / 1e6, READ[KEEP, n]))
    print('быстрый режим: итог не в счёт')
else:
    print('быстрый режим: одно чтение с библиотекой из 90 МБ, итог не в счёт')
''')
md('''
## Широкая ячейка (если она есть)

Если в `MX_BIG` лежат веса dm-2048 со вторым слоем на 512, выученной с 900 МБ на видеокарте (блокнот
`colab/enwik8_124.ipynb` сохраняет их как `enwik8__rotate124-foreign-s512-depth2-dm-2048-e33.keep`), тест читается и ею —
с 900 МБ и со всей библиотекой. Порог назван в начале: 1,0100 и ниже — широкий читатель добавляет поверх большой
библиотеки.
''')
code('''
WIDE = f'{BIG}/enwik8__rotate124-foreign-s512-depth2-dm-2048-e33.keep'
if not QUICK and os.path.exists(WIDE):
    both = [(n, f) for n, f in sizes() if n == 900 * 10 ** 6] + sizes()[-1:]
    read(both, WIDE, DEVICE)
    a, b = (READ[WIDE, n] for n, f in both)
    print('dm-2048 со вторым слоем: тест %.4f с 900 МБ, %.4f с 8,12 ГБ (%+.2f %%)' % (a, b, 100 * (b / a - 1)))
    print('к dm-256 с той же библиотекой (1,0306): %+.2f %%' % (100 * (b / 1.0306 - 1)))
    print('широкий читатель добавляет поверх большой библиотеки' if b <= 1.0100 else 'не добавляет', '(порог 1,0100)')
else:
    print('весов широкой ячейки нет — шаг пропущен')
''')

nb = {"cells": cells, "metadata": {"colab": {"provenance": []},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open('colab/enwik8_133.ipynb', 'w'), ensure_ascii=False, indent=1)
print('colab/enwik8_133.ipynb:', len(cells), 'cells;', 'with' if law else 'without', 'the law of stage 134')
