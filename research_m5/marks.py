"""Marks (stage 111): the symbols are said by words, most of them rare, and nobody says which words go together.

In stage 110 the symbols of a task were already symbols. Here every symbol is said by many words: a hidden class of
words a symbol, a few said often and most seldom (the share of the j-th word of a class falls as 1 / j ** zipf); a
story is told with a word of the class drawn at every place. What is taught is the stories in words and the answer
after every word. The marks (which words go together) are found exactly, with no weights:

  - What cannot go together. Two taught stories that are the same up to one word, and after it as far as they are
    compared, with different answers at that word or later: those two words cannot have one mark (a machine that
    reads the same marks gives the same answers). All such pairs are a graph over the words.
  - The marks of the words with enough such evidence. A few words that all cannot go with one another are the seeds of
    the marks; a word that cannot go with some word of every mark but one gets that one, and so on while words get
    marks. A word without enough evidence is left unknown.
  - The marks found are evidence for the rest. The stories are read again with the known words as their marks, so
    that stories told in different words of one mark are one story: many more pairs can then be compared, and a word
    that cannot have any mark but one gets it; and again, while words get marks.
  - The machine is found by the exact search of stage 110 (exact.py) over the beginnings of the stories told in marks,
    up to the first unknown word. Then every unknown word is tried with every mark in the stories it is in: a mark
    with which the machine says another answer than the taught one is ruled out, and a word left with one mark is
    known, exactly: one story may be enough. The machine is then found again from the longer beginnings, and so on
    while new words become known.

'Sure': the answer does not depend on the words that are not known (every reading of them, 256 at most, gives the
same answer), and every transition on the way was used on the taught stories. Otherwise the answer is a guess, and is
said to be one. Three ways of guessing are printed side by side:

  dm-weighed   (the cell) the readings of the unknown words are weighed by how often their marks followed the same
               state of the machine when taught, and the answer with the most weight is given; when there are more
               readings than 256, the heaviest 256 are kept at every word;
  dm-spare     the same, but when readings had to be dropped, a small LSTM taught on the words answers instead;
  dm-most      the answer of most of the readings kept, unweighed.

The spare path: when no machine is found, or the machine was found from too little (fewer than a tenth of the taught
stories are told entirely in known words), the small LSTM answers everything, and is never sure.

    python marks.py FOLDER [NAMES ...] [--per 300] [--zipf 1.0] [--kinds dm lstm stack transformer] [--stories 2000]
"""
import argparse, itertools, math, os, random, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dmcell, exact
from worlds import strict


def teller(k, per, zipf, rng, allowed=None):
    """Says a story of symbol numbers in words: word = symbol * per + j, j drawn with the share 1 / (j + 1) ** zipf
    (among the allowed words, when given)."""
    choice = []
    for s in range(k):
        js = [j for j in range(per) if allowed is None or s * per + j in allowed]
        choice.append((js, [1 / (j + 1) ** zipf for j in js]))
    return lambda w: [s * per + rng.choices(choice[s][0], choice[s][1])[0] for s in w]


def evidence(data, mark=None):
    """What cannot have one mark: of two taught stories that are the same up to one word and after it, with different
    answers at that word or later. The stories are a tree with the answer in every node; at every node the branches
    of two words are walked together along what they share. A word already marked is read as its mark ('m', g), so
    that stories told in different words of one mark are one story; what comes out then is also which marks an
    unknown word cannot have. Returns None when two stories read alike get different answers (a mark is wrong)."""
    mark = mark or {}
    child, lab = [{}], [None]
    for ws, ys in data:
        q = 0
        for w, y in zip(ws, ys[1:]):
            t = ("m", mark[w]) if w in mark else w
            n = child[q].get(t)
            if n is None:
                n = len(child)
                child[q][t] = n
                child.append({})
                lab.append(y)
            elif lab[n] != y:
                return None
            q = n
    apart = {}

    def differ(x, y):
        todo = [(x, y)]
        while todo:
            x, y = todo.pop()
            if lab[x] != lab[y]:
                return True
            cx, cy = child[x], child[y]
            if len(cx) > len(cy):
                cx, cy = cy, cx
            todo += [(n, cy[w]) for w, n in cx.items() if w in cy]
        return False

    for q in range(len(child)):
        kids = list(child[q].items())
        for i in range(len(kids)):
            for j in range(i + 1, len(kids)):
                (u, x), (v, y) = kids[i], kids[j]
                if (isinstance(u, tuple) and isinstance(v, tuple)) or (v in apart.get(u, ())):
                    continue
                if differ(x, y):
                    apart.setdefault(u, set()).add(v)
                    apart.setdefault(v, set()).add(u)
    return apart


def spread(data, mark, n, rounds=20):
    """The marks found so far are evidence for the rest: the stories are read with the known words as their marks, and
    a word that then cannot have any mark but one gets that one; and again, while words get marks. Returns the marks,
    for the words still unknown the marks each of them cannot have, and the number of marks. If the stories stop
    agreeing on the way (two read alike, with different answers), nothing is spread: the marks given are returned as
    they were."""
    first, n0, out = dict(mark), n, {}
    mark = dict(mark)
    for _ in range(rounds):
        apart = evidence(data, mark)
        if apart is None:
            return first, {}, n0
        out = {w: {t[1] for t in ts if isinstance(t, tuple)} for w, ts in apart.items() if not isinstance(w, tuple)}
        alone = sorted(w for w, hit in out.items() if len(hit) == n)
        if alone:  # (a word that cannot have any of the marks: one more mark)
            mark[alone[0]] = n
            n += 1
            continue
        new = {w: next(g for g in range(n) if g not in hit) for w, hit in out.items() if len(hit) == n - 1}
        if not new:
            break
        mark.update(new)
    if evidence(data, mark) is None:
        return first, {}, n0
    return mark, {w: hit for w, hit in out.items() if w not in mark and 0 < len(hit) < n}, n


def seed_marks(apart):
    """Seeds: words that all cannot go with one another, grown greedily from the word with the most evidence. Then a
    word that cannot go with some word of every mark but one gets that mark, while words get marks; a word that cannot
    go with any mark is a new seed. Returns {word: mark} and the number of marks."""
    order = sorted(apart, key=lambda w: (-len(apart[w]), w))
    if not order:
        return {}, 0
    seeds = [order[0]]
    for w in order[1:]:
        if all(w in apart[s] for s in seeds):
            seeds.append(w)
    while True:
        mark = {s: g for g, s in enumerate(seeds)}
        n, again, moved = len(seeds), False, True
        while moved and not again:
            moved = False
            for w in order:
                if w in mark:
                    continue
                hit = {mark[v] for v in apart[w] if v in mark}
                if len(hit) == n:
                    seeds.append(w)  # (it cannot go with any of the marks: one more mark)
                    again = True
                    break
                if len(hit) == n - 1:
                    mark[w] = next(g for g in range(n) if g not in hit)
                    moved = True
        if not again:
            return mark, n


def reads(m, how, plan, marks, ys):
    """How the machine reads a taught story told in marks: 1 when it says the taught answers on transitions it has;
    -1 when it says another answer somewhere before it runs out of transitions; 0 when it runs out of transitions
    first (the story then says nothing about the marks)."""
    delta, out = m
    q = 0
    for x, y in zip(exact.drive(marks, how, plan), ys[1:]):
        q = delta.get((q, x))
        if q is None:
            return 0
        if out[q] != y:
            return -1
    return 1


def explains(m, how, plan, marks, ys):
    """Does the machine say the taught answers of a story told in marks, on transitions it has?"""
    return reads(m, how, plan, marks, ys) == 1


def learn(data, mark, n, out=None, rounds=4):
    """mark: the marks of the words known so far; out: the marks some unknown words cannot have. The machine of the
    lowest price over the beginnings of the stories up to the first unknown word; then every unknown word is tried
    with every mark in the stories it is in: a mark with which the machine says another answer than the taught one is
    ruled out (a marking that takes the machine to a transition it does not have rules nothing out), and a word left
    with one mark becomes known; and again, while words become known. Returns (found, mark, may): may[word] = the
    marks left to a word still unknown."""
    syms = [f"m{g}" for g in range(n)]
    mark, may, found = dict(mark), {}, None
    for _ in range(rounds):
        md = []
        for ws, ys in data:
            c = next((i for i, w in enumerate(ws) if w not in mark), len(ws))
            if c:
                md.append(([f"m{mark[w]}" for w in ws[:c]], ys[:c + 1]))
        found = exact.search(md, syms)
        if found is None:
            return None, mark, may
        _, how, plan, m = found
        may, learnt = {w: set(range(n)) - hit for w, hit in (out or {}).items() if w not in mark}, 0
        while True:
            for ws, ys in data:
                unknown = []
                for i, w in enumerate(ws):  # (the beginning of the story with at most three unknown words)
                    if w not in mark and w not in unknown:
                        if len(unknown) == 3:
                            ws, ys = ws[:i], ys[:i + 1]
                            break
                        unknown.append(w)
                if not unknown:
                    continue
                ok = []  # (the markings of the unknown words that the machine does not contradict)
                for c in itertools.product(*[sorted(may.get(w, range(n))) for w in unknown]):
                    trial = dict(zip(unknown, c))
                    if reads(m, how, plan, [f"m{mark[w] if w in mark else trial[w]}" for w in ws], ys) >= 0:
                        ok.append(c)
                if not ok:
                    continue  # (every marking is contradicted: the story is left alone)
                for i, w in enumerate(unknown):
                    may[w] = {c[i] for c in ok}
            new = [w for w, left in may.items() if len(left) == 1]
            for w in new:
                mark[w] = next(iter(may.pop(w)))
            learnt += len(new)
            if not new:
                break
        if not learnt:
            break
    return found, mark, may


def start(kind, plan):
    """The parts before the first symbol, as a value that step() moves."""
    return {"none": None, "counter": 0, "counters": (0, 0)}[kind] if kind in ("none", "counter", "counters") else (0, (0,) * len(plan[2])) if kind == "zero" else ()


def step(kind, plan, state, x):
    """One symbol: (what the control sees, the parts after). The same as exact.drive, one step at a time, so that a
    story can be read on from the middle."""
    R = exact.READ
    if kind == "none":
        return x, None
    if kind == "counter":
        c = max(state + plan[x], 0)
        return (x, min(state, R), min(c, R)), c
    if kind == "counters":
        c = (max(state[0] + plan[x][0], 0), max(state[1] + plan[x][1], 0))
        return (x, (min(state[0], R), min(state[1], R)), min(c[0], R), min(c[1], R), (c[0] > c[1]) - (c[0] < c[1])), c
    if kind == "zero":
        sid, M, B, short = plan
        mode, c = state
        e = mode * len(sid) + sid[x]
        b = tuple(v == 0 for v in c)
        under = any(v == 0 and a[e] < 0 for v, a in zip(c, B))
        c = tuple(max(v + a[e], 0) for v, a in zip(c, B))
        return ((x, mode, under, not any(c)) if short else (x, mode, b, tuple(v == 0 for v in c))), (M[mode][sid[x]], c)
    end = 0 if kind == "queue" else -1
    b = state[end] if state else None
    if plan[x] == 1:
        state = state + (x,)
    elif plan[x] == 2 and state:
        state = state[1:] if kind == "queue" else state[:-1]
    return (x, b, state[end] if state else None), state


def before(kind, state):
    """What the parts show before a symbol is read (what the choice of the symbol can depend on)."""
    R = exact.READ
    if kind == "none":
        return None
    if kind == "counter":
        return min(state, R)
    if kind == "counters":
        return (min(state[0], R), min(state[1], R))
    if kind == "zero":
        return (state[0], tuple(v == 0 for v in state[1]))
    return state[0 if kind == "queue" else -1] if state else None


def speaker(m, how, plan, mark, may, n, whole, labels, width=256):
    """say(story in words) -> (the answer, whether it is sure, the answer of most readings, whether readings were dropped).

    A word left with several marks is read with each of them. When there are no more than `width` readings of the
    story and every one of them gives one answer on taught transitions, the answer does not depend on what is not
    known, and is sure. Else it is a guess: a reading weighs as the product, over its words, of the share its mark had
    among the taught ones in the same state of the control and with the same showing of the parts (counted on the
    taught stories with every word known), and the answer with the most weight is given. The story is read once, all
    the readings side by side; when there are more of them than `width`, the heaviest `width` are kept at every word."""
    delta, out = m
    told = lambda w: [f"m{mark[x]}" for x in w]
    use, at = {}, {}
    for i, (ws, _) in enumerate(whole):
        q, state, seen = 0, start(how, plan), []
        for x in told(ws):
            c = (q, before(how, state))
            use[c, x] = use.get((c, x), 0) + 1
            at[c] = at.get(c, 0) + 1
            r, state = step(how, plan, state, x)
            seen.append(r)
            q = delta.get((q, r), q)
        if i < 50:  # (the step-by-step reading must be the reading of exact.drive)
            assert seen == list(exact.drive(told(ws), how, plan)), "step() and exact.drive() disagree"

    def say(w):
        beam, cut = [(0.0, 0, start(how, plan), True, {})], False  # (weight, state of the control, parts, all taught so far, marks tried)
        for x in w:
            wider = []
            for v, q, state, sr, trial in beam:
                if x in mark or x in trial:
                    tries = [(mark[x] if x in mark else trial[x], trial)]
                else:
                    tries = [(g, {**trial, x: g}) for g in sorted(may.get(x) or range(n))]
                c = (q, before(how, state))
                for g, t in tries:
                    r, after = step(how, plan, state, f"m{g}")
                    nxt = delta.get((q, r))
                    wider.append((v + math.log((use.get((c, f"m{g}"), 0) + 0.01) / (at.get(c, 0) + 1)), q if nxt is None else nxt, after, sr and nxt is not None, t))
            if len(wider) > width:
                wider.sort(key=lambda b: -b[0])
                wider, cut = wider[:width], True
            beam = wider
        top, total, count = max(b[0] for b in beam), {}, {}
        for v, q, _, _, _ in beam:
            total[out[q]] = total.get(out[q], 0.0) + math.exp(v - top)
            count[out[q]] = count.get(out[q], 0) + 1
        return max(sorted(total), key=total.get), not cut and len(total) == 1 and all(b[3] for b in beam), max(sorted(count), key=count.get), cut

    return say


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("names", nargs="*")
    ap.add_argument("--kinds", nargs="*", default=["dm", "lstm", "stack", "transformer"])
    ap.add_argument("--per", type=int, default=300, help="words a symbol")
    ap.add_argument("--zipf", type=float, default=1.0, help="the share of the j-th word of a symbol falls as 1 / j ** zipf")
    ap.add_argument("--stories", type=int, default=2000)
    ap.add_argument("--longest", type=int, default=24)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--widths", type=int, nargs="*", default=[48, 128])
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--most", type=int, default=8, help="the most marks tried")
    ap.add_argument("--width", type=int, default=256, help="the most readings of a story kept side by side")
    ap.add_argument("--support", type=float, default=0.1, help="a machine is trusted when at least this share of the taught stories is told in known words")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--long", type=int, default=60)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    log = lambda *x: print(*x, flush=True)
    names = sorted(d for d in os.listdir(a.folder) if os.path.exists(os.path.join(a.folder, d, "family.py")))
    for name in [n for n in names if not a.names or n in a.names]:
        syms, rule = strict.load(os.path.join(a.folder, name, "family.py"))
        t0 = time.time()
        k, V = len(syms), len(syms) * a.per
        sid = {s: i for i, s in enumerate(syms)}
        letters = dmcell.stories(rule, syms, min(a.stories, 2000), a.longest, random.Random(7))
        tell = teller(k, a.per, a.zipf, random.Random(11))
        data = [(tell([sid[s] for s in w]), ys) for w, ys in letters]  # (what is taught: words and answers)
        met = {}
        for ws, _ in data:
            for w in ws:
                met[w] = met.get(w, 0) + 1
        twin = list(range(k))  # (for the log only: symbols that the rule does not tell apart on the taught stories are one class)
        for i in range(k):
            for j in range(i):
                maps = ({syms[i]: syms[j]}, {syms[j]: syms[i]})
                if twin[j] == j and all([rule([m.get(x, x) for x in w[:c]]) for c in range(len(w) + 1)] == list(ys)
                                        for m in maps for w, ys in letters if any(x in m for x in w)):
                    twin[i] = j
                    break
        if a.stories > 2000:  # (more stories are added to the first 2000, so that the tests, told in the words of those, stay the same)
            tell = teller(k, a.per, a.zipf, random.Random(12))
            data += [(tell([sid[s] for s in w]), ys) for w, ys in dmcell.stories(rule, syms, a.stories - 2000, a.longest, random.Random(8))]
        labels = sorted({y for _, ys in data for y in ys})
        lid = {l: i for i, l in enumerate(labels)}
        wid = {w: w for w in range(V)}
        X, Y = dmcell.tensors(data, wid, lid)
        short = {2: 14, 3: 9, 4: 8, 5: 7, 6: 7, 7: 6, 8: 6}.get(k, 5)
        tests = {f"every<={short}": [(list(w), rule(w)) for n in range(1, short + 1) for w in itertools.product(syms, repeat=n)]}
        rs = random.Random(5)
        for L in (100, 500):
            tests[f"alive{L}"] = [(w, rule(w)) for w in (strict.alive(rule, syms, L, rs) for _ in range(a.long))]
        tell = teller(k, a.per, a.zipf, random.Random(13), set(met))  # (the tests are told in the words met in the first 2000 taught stories)
        tests = {key: [(tell([sid[s] for s in w]), y) for w, y in ws] for key, ws in tests.items()}
        T = {key: dmcell.ends(ws, wid, lid) for key, ws in tests.items()}
        log(f"{name}: {k} symbols{'' if len(set(twin)) == k else f' ({len(set(twin))} that the rule tells apart)'} said by {V} words, {len(met)} of them met, {sum(c >= 20 for c in met.values())} met 20 times or more, "
            f"{sum(c == 1 for c in met.values())} met once; answers {labels}, {len(data)} stories of up to {a.longest} words ({time.time() - t0:.0f} s)")

        def score(model):
            return [(key,) + dmcell.answers(model, Xt, Yt, None, 2000 if key.startswith("every") else 60)[::2] for key, (Xt, Yt) in T.items()]

        spare = None
        for kind in a.kinds:
            if kind == "dm":
                t1 = time.time()
                apart = evidence(data)
                mark, n = seed_marks(apart)

                def strangers(mark):  # (for the log only: words whose mark is mostly of another symbol, one the rule tells apart from theirs)
                    by = {}
                    for w, g in mark.items():
                        by.setdefault(g, {}).setdefault(twin[w // a.per], 0)
                        by[g][twin[w // a.per]] += 1
                    return sum(sum(c.values()) - max(c.values()) for c in by.values())

                log(f"    marks: {len(apart)} words with evidence, {n} marks, {len(mark)} words marked ({strangers(mark)} of them with the mark of another symbol) ({time.time() - t1:.0f} s)")
                out = {}
                if 2 <= n <= a.most:
                    seeds = len(mark)
                    mark, out, n = spread(data, mark, n)
                    log(f"    marks spread: {len(mark)} words marked ({strangers(mark)} of them with the mark of another symbol), {len(out)} more with some marks ruled out ({time.time() - t1:.0f} s)"
                        if len(mark) > seeds or out else f"    marks spread: nothing new ({time.time() - t1:.0f} s)")
                found, mark, may = learn(data, mark, n, out) if 2 <= n <= a.most else (None, mark, {})
                whole = [(ws, ys) for ws, ys in data if all(w in mark for w in ws)]
                why = "no machine"
                if found is not None and len(whole) < a.support * len(data):
                    why = f"a machine from too little: {len(whole)} of the {len(data)} taught stories are told in known words ({len(mark)} of {len(met)} words known)"
                    found = None
                t2 = time.time()
                torch.manual_seed(0)  # (the spare path: a small LSTM on the words, which never says it is sure)
                spare = dmcell.Rival("lstm", V, len(labels), 48, a.layers).to(a.device)
                dmcell.teach_rival(spare, X, Y, a.epochs, random.Random(0))
                spare_taught, spare_weights = dmcell.answers(spare, X, Y)[1], sum(p.numel() for p in spare.parameters())
                spare.eval()
                guess = {}
                with torch.no_grad():
                    for key, (Xt, Yt) in T.items():
                        step_ = 2000 if key.startswith("every") else 60
                        guess[key] = []
                        for i in range(0, len(Xt), step_):
                            last = (Yt[i:i + step_] != -1).sum(1) - 1
                            got = spare(Xt[i:i + step_].to(a.device)).cpu()[torch.arange(len(last)), last].argmax(-1)
                            guess[key] += [labels[int(g)] for g in got]
                log(f"    the spare LSTM of width 48: {spare_weights} weights, taught {spare_taught:.3f} % ({time.time() - t2:.0f} s)")
                if found is None:
                    log(f"    dm: {why}; the spare LSTM answers, never sure ({time.time() - t1:.0f} s)")
                    cells = " | ".join(f"{key} {100 * sum(g == y for g, (_, y) in zip(guess[key], ws)) / len(ws):.2f} sure 0 wrong 0 of {len(ws)}" for key, ws in tests.items())
                    for kind_ in ("dm-spare", "dm-weighed", "dm-most"):
                        log(f"RESULT {name} {kind_} weights {spare_weights} bank spare-lstm-48 marks {n} known 0 strangers 0 met {len(met)} taught {spare_taught:.3f} rows 0 | {cells}")
                    continue
                bits, how, plan, m = found
                msyms = [f"m{g}" for g in range(n)]
                told_ok = sum(explains(m, how, plan, [f"m{mark[w]}" for w in ws], ys) for ws, ys in whole)
                say = speaker(m, how, plan, mark, may, n, whole, labels, a.width)
                lines = {"dm-spare": [], "dm-weighed": [], "dm-most": []}
                for key, ws in tests.items():
                    right = {k_: 0 for k_ in lines}
                    sure = wrong = dropped = 0
                    for (w, y), r in zip(ws, guess[key]):
                        g, sr, common, cut = say(w)
                        right["dm-weighed"] += g == y
                        right["dm-most"] += common == y
                        right["dm-spare"] += (r if cut else g) == y  # (too many readings to follow: the spare LSTM answers)
                        sure += sr
                        wrong += sr and g != y
                        dropped += cut
                    for k_ in lines:
                        lines[k_].append(f"{key} {100 * right[k_] / len(ws):.2f} sure {sure} wrong {wrong} of {len(ws)}" + (f" spare {dropped}" if k_ == "dm-spare" else ""))
                log(f"    dm: {n} marks, {len(mark)} of {len(met)} words known ({strangers(mark)} of them with the mark of another symbol), {len(may)} left with several marks; "
                    f"of the {len(whole)} taught stories with every word known {told_ok} explained; "
                    f"{exact.words(how, plan, msyms)}; a control of {len(m[1])} states and {len(m[0])} transitions, {bits:.0f} bits ({time.time() - t1:.0f} s)")
                about = f"bank search-{how} marks {n} known {len(mark)} strangers {strangers(mark)} met {len(met)} taught {100 * told_ok / max(1, len(whole)):.3f} rows {len(m[0])}"
                for k_ in lines:
                    log(f"RESULT {name} {k_} weights {spare_weights if k_ == 'dm-spare' else 0} {about} | " + " | ".join(lines[k_]))
                continue
            for width in a.widths:
                if kind == "lstm" and width == 48 and spare is not None:
                    model = spare  # (the spare LSTM of the cell is this very rival: the same seed, the same stories)
                else:
                    torch.manual_seed(0)
                    model = dmcell.Rival(kind, V, len(labels), width, a.layers).to(a.device)
                    dmcell.teach_rival(model, X, Y, a.epochs, random.Random(0))
                params = sum(p.numel() for p in model.parameters())
                ev = dmcell.answers(model, X, Y)[1]
                sc = score(model)
                log(f"RESULT {name} {kind}-{width} weights {params} seed 0 taught {ev:.3f} | " +
                    " | ".join(f"{key} {v:.2f} sure99 {s[0]} wrong {s[1]}" for key, v, s in sc))


if __name__ == "__main__":
    main()
