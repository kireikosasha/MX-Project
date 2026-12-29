print('\n===== cell 2 =====', flush=True)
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

assert digest(READER) == ('457d27eb8931aafc617780d2ffd2ebf791de8eda0e48f3505e32c30373e07b2f' if LIBRARY == 900 else '003246036c3fa384e10e711c2b1bde3fa236b717f45547d15072e7e1dba5f57c'), 'the reader is not the kept reader'
print('ядер:', CORES, '| словарь из', LIBRARY, 'МБ библиотеки:', VECTORS or 'будет сосчитан', '| читатель:',
      os.path.basename(READER), '— 340 722 веса')
print('\n===== cell 4 =====', flush=True)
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
print('\n===== cell 6 =====', flush=True)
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
print('\n===== cell 8 =====', flush=True)
def ask(pages_file):
    ENV['MX_PAGES'] = pages_file
    stream(['bash', S214 + '/own214.sh'], log=LOG)

ask(PAGES_FILE)
print('\n===== cell 10 =====', flush=True)
if EXAMPLE and not os.environ.get('MX_PAGES'):
    ask(M5 + '/colab/pages_214.json')
