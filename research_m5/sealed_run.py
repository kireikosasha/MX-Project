"""One shot of the frozen learner (cells.py) on sealed families written by others.

A family is a folder with family.py that defines ALPHABET (a list of token strings) and answer(seq) -> str for any
sequence of tokens. The learner sees what it always sees: 300 sequences of 1-4 tokens with their answers, and may ask
the answers of up to 40 more of its own choosing; it is tested on 300 sequences of length 20, 100 and 500. Nothing in
cells.py was changed for these families; the commit of the code and the hashes of the families are written down before
the run.

    python sealed_run.py FOLDER_OF_FAMILIES [--minutes 30]
"""
import argparse, hashlib, importlib.util, multiprocessing as mp, os, random, sys, time
import cells


def load(path):
    spec = importlib.util.spec_from_file_location("family", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.ALPHABET), mod.answer


APART = (2000, 40)  # (stage 102) random stories looked over for one on which two machines part, of at most so many symbols


def step(m, st, a):
    """The state after symbol a and what is shown, for a machine of parts.py or of guarded.py / lists.py."""
    if hasattr(m, "summed"):  # (parts.py: the state holds the number shown, or the index of the label)
        st, _ = m.next(st, a)
        return st, str(st[1]) if m.summed else m.names[st[1]]
    return m.next(st, a)


def misses(m, H):
    """Whether m shows something else than was heard after some beginning heard."""
    st = [None] * len(H.parent)
    st[0] = m.start()
    for n in range(1, len(H.parent)):
        st[n], y = step(m, st[H.parent[n]], H.sym[n])
        if y != H.shown[n]:
            return True
    return False


def apart(m, n, syms, rng):
    """The shortest beginning, among random stories, after which m and n show different things (None: none found)."""
    best = None
    for _ in range(APART[0]):
        w = [rng.choice(syms) for _ in range(rng.randint(1, APART[1]))]
        s, t = m.start(), n.start()
        for i, x in enumerate(w):
            s, y = step(m, s, syms.index(x))
            t, z = step(n, t, syms.index(x))
            if y != z:
                if best is None or i + 1 < len(best):
                    best = w[:i + 1]
                break
    return best


def crossed(m, syms, oracle, data, rng, H, a, spent, t0, name):
    """Stage 102. parts.py is sure of m. One learner's being sure is no proof: here the nets look, on everything heard,
    for a machine of their own. While one answers everything heard and shows something else than m after some story,
    that story is asked (it counts once); m stays sure only if it answers every such story rightly."""
    import nets
    if m.start()[1] is None:
        return m, spent, None
    end, asked, said, n = min(t0 + a.minutes * 60 * a.guarded, time.time() + a.cross), 0, "agreed", None
    while time.time() + 20 < end and spent < a.asks - a.keep_asks:
        n, k, _, _ = nets.learn(syms, oracle, data, rng, max(0, a.asks - spent - a.keep_asks), end, H, cap=a.cap)
        spent, asked = spent + k, asked + k
        if misses(m, H):  # (what the nets asked, m answered wrongly)
            m.sure, said = False, "parts.py wrong"
            break
        if n is None or misses(n, H):
            said = "no net" if n is None else "agreed"
            break
        w = apart(m, n, syms, random.Random(spent))
        if w is None:
            break
        H.add(list(w), [oracle(list(w[:i])) for i in range(1, len(w) + 1)])
        spent, asked = spent + 1, asked + 1
        if misses(m, H):
            m.sure, said = False, "parts.py wrong"
            break
        said = "the net wrong"
    print(f"{name}: parts.py sure; crossed by nets.py, asked {asked} ({said}, {time.time() - t0:.0f} s)", file=sys.stderr,
          flush=True)
    return m, spent, (n if not m.sure and n is not None and not misses(n, H) else None)


def taught(syms, oracle, data):
    """The stories taught on, as parts.Heard (what guarded.py starts from when told nothing else)."""
    import parts
    H = parts.Heard(syms, oracle([]))
    for w, _ in data:
        H.add(list(w), [oracle(list(w[:i])) for i in range(1, len(w) + 1)])
    return H


def first_miss(m, H):
    """The shortest beginning heard after which m shows something else than was heard (None: none), as a story."""
    st, best = [None] * len(H.parent), None
    st[0] = m.start()
    depth = [0] * len(H.parent)
    for n in range(1, len(H.parent)):
        p = H.parent[n]
        depth[n] = depth[p] + 1
        if st[p] is None or (best is not None and depth[n] >= depth[best]):
            continue
        st[n], y = step(m, st[p], H.sym[n])
        if y != H.shown[n]:
            best, st[n] = n, None
    if best is None:
        return None
    w = []
    while best:
        w.append(H.syms[H.sym[best]])
        best = H.parent[best]
    return w[::-1]


def merge(H, G):
    """Everything G heard put into H."""
    kids = set(G.parent[1:])
    back = {n: w for w, n in G.index.items()}
    for n in range(1, len(G.parent)):
        if n not in kids:
            w = back[n]
            H.add(list(w), [G.shown[G.index[w[:i]]] for i in range(1, len(w) + 1)])


def one(path, out, a):
    syms, answer = load(path)
    oracle = lambda w: str(answer(list(w)))
    rng = random.Random(a.seed)
    data = []
    for _ in range(a.teach):
        w = tuple(rng.choice(syms) for _ in range(rng.randint(1, a.longest)))
        data.append((w, oracle(w)))
    t0 = time.time()
    begin, known, spent, taken, H, later, first, whole, second = None, [], 0, None, None, set(), None, False, None
    third = None  # (stage 103: the program of progs.py, when the machine kept after the lists is another one)
    if a.parts and a.watch:  # first the rule as a few small parts (parts.py); if it is not sure of one, the machine as a
        import parts            # table (cells.py), with the questions left and the stories already heard
        try:
            oracle([])  # (parts.py reads the display before any symbol; a rule that shows nothing then is left to cells.py)
        except Exception:
            parts = None
        if parts is not None:
            own = a.asks - a.keep_asks - a.share if a.guarded and a.share else a.asks  # (--share: what parts may ask)
            m, spent, H, whole = parts.learn(syms, oracle, data, rng, own, quiet=True, give_up=a.asks // 2,
                                             deadline=time.time() + a.minutes * 60 * 0.2)
            pre = None  # (stage 102: the net that showed parts.py wrong, if it answers everything heard)
            if m.sure and a.cross and a.guarded and a.nets:  # (stage 102: sure only if the nets do not say otherwise)
                m, spent, pre = crossed(m, syms, oracle, data, rng, H, a, spent, t0,
                                        os.path.basename(os.path.dirname(path)))
            if m.sure:
                taken = m
            else:
                first = m  # (the machine of parts it stopped with: see below)
            if taken is None and a.guarded:  # then the quantities that wait on each other, found together (guarded.py),
                import guarded              # on the stories parts heard, with the questions left but a.keep_asks
                family = guarded.TABLES
                if a.lists:  # (stage 97: the machine of parts said as lists of commands, lists.py)
                    import lists
                    family = lists.LISTS
                n, n_asked, said = None, 0, ""
                Hl = taught(syms, oracle, data) if a.fresh else H  # (stage 102, --fresh: the lists start from the
                # stories taught on; what parts.py and the nets asked, long stories, they are checked on afterwards. The
                # nets, whose formulas are small, are helped by those stories: they go on from all that was heard)
                if a.nets and pre is not None:
                    n, level = pre, pre.level
                    said = f"nets.py 0 (the net of the cross, {'sure' if n.sure else 'found'}, level {level}), "
                elif a.nets:  # (stage 101: first the machine as a net of transitions, level by level, nets.py)
                    import nets
                    n, n_asked, _, level = nets.learn(syms, oracle, data, rng, max(0, a.asks - spent - a.keep_asks),
                                                      t0 + a.minutes * 60 * a.guarded, H, cap=a.cap)
                    spent += n_asked
                    said = (f"nets.py {n_asked} ({'nothing' if n is None else ('sure' if n.sure else 'found') + f', level {level}'}, "
                            f"{time.time() - t0:.0f} s), ")
                g, g_asked = (n, 0) if n is not None and n.sure else \
                    guarded.learn(syms, oracle, data, rng, max(0, a.asks - spent - a.keep_asks),
                                  t0 + a.minutes * 60 * a.guarded - a.progs, Hl, cap=a.cap, family=family)[:2]
                spent += g_asked
                while a.fresh and g is not None and g is not n and time.time() + 20 < t0 + a.minutes * 60 * a.guarded:
                    w = first_miss(g, H)  # (the same for the machine of the lists)
                    if w is None:
                        break
                    Hl.add(w, [H.shown[H.index[tuple(w[:i])]] for i in range(1, len(w) + 1)])
                    g, k = guarded.learn(syms, oracle, data, rng, max(0, a.asks - spent - a.keep_asks),
                                         t0 + a.minutes * 60 * a.guarded, Hl, cap=a.cap, family=family)[:2]
                    g_asked, spent = g_asked + k, spent + k
                if a.fresh and g is not None and first_miss(g, H) is not None:
                    g = None  # (time ran out before the lists answered what parts.py heard)
                if n is not None and not n.sure and (g is None or not g.sure) and not guarded.wrong(n, Hl) and \
                        not guarded.wrong(n, H):
                    g = n  # (neither sure: the net answered rightly what lists.py went on to ask)
                pr, p_asked = None, 0
                if a.progs and not (g is not None and g.sure):  # (stage 103: the rule as a short program over a few
                    import progs  # whole numbers, progs.py, in the last a.progs seconds of the time of these learners)
                    for sp in getattr(H, "spaces", {}).values():
                        sp.delete()  # (the memory of the solvers of the lists)
                    H.spaces = {}
                    pr, p_asked, _ = progs.learn(syms, oracle, data, rng, max(0, a.asks - spent - a.keep_asks),
                                                 t0 + a.minutes * 60 * a.guarded, H, cap=a.cap)
                    spent += p_asked
                    said += (f"progs.py {p_asked} ({'nothing' if pr is None else 'sure' if pr.sure else 'found'}, "
                             f"{time.time() - t0:.0f} s), ")
                    for sk in getattr(H, "psk", {}).values():
                        sk.s.delete()  # (the memory of its solvers)
                    H.psk, H.ptmpls = {}, None
                    if pr is not None and (pr.sure or g is None) and not guarded.wrong(pr, H):
                        g = pr  # (sure; or the lists found nothing and the program answers everything heard)
                    elif pr is not None and not guarded.wrong(pr, H):
                        third = pr  # (not sure, and the lists found a machine of their own: both go on as candidates)
                if a.fresh:
                    for sp in getattr(Hl, "spaces", {}).values():
                        sp.delete()
                    Hl.spaces = {}
                    merge(H, Hl)  # (what the lists asked is heard by all that follow)
                print(f"{os.path.basename(os.path.dirname(path))}: parts.py asked {spent - g_asked - n_asked - p_asked}, {said}guarded.py "
                      f"{g_asked} ({'sure' if g is not None and g.sure else 'found' if g is not None else 'nothing'}, "
                      f"{time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
                for sp in getattr(H, "spaces", {}).values():
                    sp.delete()  # (the solvers' memory, before the table is looked for)
                H.spaces = {}
                if g is not None and g.sure:
                    taken = g
                else:
                    second = g
            if taken is None:
                known = [w for w in H.index if w and not any(len(v) > len(w) and v[:len(w)] == w for v in H.index)]
    plain = oracle
    if taken is None and H is not None:  # (what the second learner asks is kept: see below)
        oracle = lambda w: (later.add(tuple(w)), plain(w))[1]
    # a number that never went down, in anything heard, is a count: what is looked for is what each symbol adds to it.
    # A number that goes up and down is a quantity with ends of its own, and is learnt as before
    count = lambda: all(int(oracle(list(w[:i]))) >= int(oracle(list(w[:i - 1])))
                        for w in [x for x, _ in data] + known for i in range(1, len(w) + 1))
    if taken is None and a.sum and a.watch and all(y.lstrip("-").isdigit() and str(int(y)) == y for _, y in data) and count():
        begin = int(oracle([]))  # (the display before any symbol)
        shown, oracle = oracle, cells.added(oracle)
        data = [(w, oracle(w)) for w, _ in data]
    reserve = a.reserve * (a.asks - spent) // a.asks  # (of the questions left, the same share is kept for the last check)
    m, asked = (taken, 0) if taken is not None else \
        cells.learn(syms, oracle, data, rng, a.asks - spent, a.seconds, a.longest, quiet=True, workers=a.workers, known=known, lazy=a.lazy,
                           shorten=a.shorten, reserve=reserve, explore=a.explore, frugal=a.frugal, slack=a.slack, guards="tests" if a.tests else a.guards, build=a.build, plan=a.plan, committee=a.committee, flags=a.flags, cascades=a.cascades, rules=a.rules, keep=a.keep, watch=a.watch, dep=a.dep, warm=a.warm, patience=a.patience, tier=a.tier, tour_=a.tour, anchor=a.anchor, far=a.far, deep=a.deep, mealy=a.mealy or begin is not None, reach=a.reach, pairs=a.pairs, rare=a.rare,
                           deadline=t0 + a.minutes * 60 - 180 if a.deadline else None)
    asked += spent
    oracle = plain
    if begin is not None and m is not None:
        m = cells.Summed(m, begin)
    asked_later, stood = [], False
    if taken is None and H is not None and (m is None or not m.sure):
        # neither learner is sure. The machine of parts was kept before the second learner asked anything: if it answers
        # every story the second learner went on to ask (five at least), it has passed a check it was not fitted to, and
        # it is told, its tables read off all that is heard now (not sure). If the second learner found nothing at all,
        # or what it tells answers something heard wrongly (it was stopped by the time), the parts are looked for once
        # more on everything heard by the two, and told if they explain it all (not sure).
        fresh = [w for w in later if w and w not in H.index]  # (what parts.py had not heard)
        asked_later = [w for w in sorted(fresh, key=len) if not any(len(v) > len(w) and v[:len(w)] == w for v in fresh)]
        stood = whole and len(asked_later) >= 5 and all(first.run(list(w[:i])) == oracle(list(w[:i]))
                                                        for w in asked_later for i in range(1, len(w) + 1))
        wrong = m is not None and any(m.run(list(w[:i])) != oracle(list(w[:i])) for w in known + asked_later
                                      for i in range(1, len(w) + 1))
        if stood or m is None or wrong:
            for w in asked_later:
                H.add(list(w), [oracle(list(w[:i])) for i in range(1, len(w) + 1)])
            V = parts.View(H, first.summed)
            if stood and V.slots == first.V.slots:
                m, _ = parts.machine(V, first.found)
            elif time.time() < t0 + a.minutes * 60 - 120:
                mp, whole2 = parts.explained(H, lambda *x: None, None, lambda: time.time() > t0 + a.minutes * 60 - 60)
                if whole2:
                    m = mp
            if m is not None:
                m.sure = False
    if taken is None and (second is not None or third is not None) and (m is None or not m.sure):
        # the machine of quantities found together, not sure, is told when it answers everything heard by all the
        # learners and what is told otherwise does not; and (--foretold, stage 98) when it answered rightly the stories
        # the table went on to ask after it (five at least) and what is told otherwise was fitted to them: of two
        # machines that answer everything, the one that foretold what it had not heard (Dawid 1984, the prequential
        # principle), not the one looked for again on it
        heard = known + [w for w in later if w]
        ok = lambda x: x is not None and all(x.run(list(w[:i])) == oracle(list(w[:i])) for w in heard for i in range(1, len(w) + 1))
        foretold = a.foretold and len(asked_later) >= 5 and not stood
        for x in (second, third):  # (the machine kept after the lists, then the program of progs.py)
            if x is not None and ok(x) and (not ok(m) or foretold):
                m = x
                break
    if a.save and m is not None and hasattr(m, "table"):  # (the rule in words)
        os.makedirs(a.save, exist_ok=True)
        open(os.path.join(a.save, os.path.basename(os.path.dirname(path)) + ".txt"), "w").write(str(m) + "\n" + m.table() + "\n")
        if hasattr(m, "code"):  # (and as a program: ALPHABET and answer(seq), as family.py is written)
            open(os.path.join(a.save, os.path.basename(os.path.dirname(path)) + ".rule.py"), "w").write(m.code())
    if a.save:  # (the machine itself, for a check that needs more than its answers: external/mealy_dot.py --same)
        import pickle
        os.makedirs(a.save, exist_ok=True)
        pickle.dump(m, open(os.path.join(a.save, os.path.basename(os.path.dirname(path)) + ".pkl"), "wb"))
    res = {"found": None if m is None else str(m), "asked": asked, "seconds": round(time.time() - t0),
           "sure": None if m is None else m.sure}
    for L in (20, 100, 500):
        tr = random.Random(1000 + L)
        seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
        gold = [oracle(s) for s in seqs]
        res[L] = None if m is None else 100 * sum(m.run(s) == g for s, g in zip(seqs, gold)) / len(seqs)
        res[f"most{L}"] = 100 * max(gold.count(g) for g in set(gold)) / len(gold)   # the share of the commonest answer
    out.put(res)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--minutes", type=float, default=30, help="the time one family may take before it counts as not taken")
    ap.add_argument("--teach", type=int, default=300)
    ap.add_argument("--longest", type=int, default=4)
    ap.add_argument("--asks", type=int, default=40)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slack", type=float, default=8, help="a second machine is looked for among the shapes at most so many bits longer")
    ap.add_argument("--warm", action="store_true", help="the solver of every shape is kept from one search to the next (what it learned stays; a second machine is looked for under an assumed literal, on short stories first); one worker")
    ap.add_argument("--patience", type=float, default=0, help="when the search for a second machine has taken so many seconds of the solver's limit without one, one story of the check is asked meanwhile")
    ap.add_argument("--part", type=int, default=0, help="a search begins with so many of the stories (40 if not given) and adds those its machine answers wrongly; a large number: all of them at once")
    ap.add_argument("--tier", type=float, default=0, help="so many bits are added to the price of a shape for a second cell that moves apart from the first (and twice as many for moves priced by the rule, which --rules then adds beside the tables)")
    ap.add_argument("--tour", type=int, default=0, help="with --watch: a story asked goes on, up to so many symbols, through the moves of the kept machine that no story heard has made")
    ap.add_argument("--anchor", type=float, default=0, help="the machines whose states are the answers, each with a few hidden values, are tried right after the shapes at most so many bits long")
    ap.add_argument("--far", type=int, default=0, help="with --watch: eight of the twelve plain stories of the check are of up to so many symbols (a long story heard is checked, not put into the formulas)")
    ap.add_argument("--deep", type=int, default=0, help="with --warm and --build: the last search for a second machine writes stories of up to so many symbols")
    ap.add_argument("--zlong", type=int, default=0, help="with --warm: a shape with a whole number is first told only the stories of at most so many symbols; a longer one when its machine answers it wrongly")
    ap.add_argument("--save", default="", help="a folder to write the machines found into (NN-name.pkl)")
    ap.add_argument("--mealy", action="store_true", help="also machines whose answer is of the last move: read from the state before the last symbol and that symbol")
    ap.add_argument("--reach", action="store_true", help="with --watch: the plain stories of the check begin at the places of the kept machine, the least visited first")
    ap.add_argument("--room", type=int, default=0, help="megabytes a process may hold before the kept solvers used longest ago go (2500 if not given)")
    ap.add_argument("--alike", action="store_true", help="with --mealy: of the machines that explain the stories, the one where the fewest moves with the same answer lead to different places")
    ap.add_argument("--rare", action="store_true", help="with --watch: before a second machine is looked for, every symbol is tried after every beginning that ends in an answer barely seen (at most half the questions); with --pairs, first the pairs whose first move leads to the place the fewest stories heard have been in")
    ap.add_argument("--parts", action="store_true", help="with --watch: first the rule is looked for as a few small parts (parts.py: counters, levels and circles moved by a few events), with at most half the questions unless it comes to answer them; the machine as a table is looked for only if that one is not sure")
    ap.add_argument("--lazy", action="store_true", help="with --parts and --far: the stories the first learner asked are not put into the formulas of the second; its machine is checked on them, and the shortest beginning it answers wrongly is taught on")
    ap.add_argument("--guarded", type=float, default=0, help="with --parts: when the parts are not sure, the quantities that wait on each other are looked for together (guarded.py), until this share of the minutes has gone")
    ap.add_argument("--keep-asks", type=int, default=10, help="with --guarded: so many questions are left to the table")
    ap.add_argument("--foretold", action="store_true", help="with --guarded: of the machines that answer everything heard, "
                    "none sure, the one of guarded.py is told when it answered rightly the five stories or more the table "
                    "asked after it, unless the machine of parts stood the same check")
    ap.add_argument("--share", type=int, default=0, help="with --guarded: so many questions parts.py leaves to guarded.py "
                    "(besides --keep-asks): one learner does not spend the questions of the next")
    ap.add_argument("--lists", action="store_true", help="with --guarded: the machine of parts is said as lists of guarded commands (lists.py), not as one table")
    ap.add_argument("--nets", action="store_true", help="with --guarded: first the machine is looked for as a net of transitions (nets.py), level by level; lists.py or the table goes on with the time left")
    ap.add_argument("--progs", type=float, default=0, help="with --guarded: after the nets, the rule is looked for as a short program over a few whole numbers (progs.py) for at most so many seconds, with questions; lists.py or the table goes on with the time left")
    ap.add_argument("--fresh", action="store_true", help="with --guarded: lists.py starts from the stories taught on, not from all parts.py and nets.py heard; its machine is checked on what they heard, and the shortest beginning it answers wrongly is taught on")
    ap.add_argument("--cross", type=float, default=0, help="with --nets: when parts.py is sure, nets.py looks for a machine of its own for at most so many seconds; a story after which the two show different things is asked, and parts.py stays sure only if it answers every such story rightly")
    ap.add_argument("--cap", type=int, default=0, help="with --guarded: it gives up when the cheapest machine costs more")
    ap.add_argument("--sum", action="store_true", help="with --watch, when every answer is a whole number that never goes down in the stories heard (a count): the machine is looked for that answers what each symbol adds to the number shown (the answer of the last move, as with --mealy), and the number is told as the sum")
    ap.add_argument("--pairs", action="store_true", help="with --watch: stories are asked through the pairs of moves of the kept machine that no story has made, and a machine is sure only when none is left")
    ap.add_argument("--engine", default="", help="the solver (of pysat's; glucose4 if not given)")
    ap.add_argument("--dep", action="store_true", help="every body at ceilings of its price, each move priced by what it depends on (the state, the read of the first cell)")
    ap.add_argument("--watch", action="store_true", help="the answer is seen after every symbol (of the stories taught on and of every story asked; a story asked is still one question)")
    ap.add_argument("--keep", action="store_true", help="no answer paid for is thrown away (the check stories, the halving's beginnings)")
    ap.add_argument("--rules", action="store_true", help="moves that read the numbers priced by the rule: a move by default and a few exceptions")
    ap.add_argument("--deadline", action="store_true", help="three minutes before the limit the learner stops and tells its last machine, not sure")
    ap.add_argument("--cascades", action="store_true", help="a level or circle driving a second one by its value, the answer read from the second")
    ap.add_argument("--flags", action="store_true", help="a control made of switches (each symbol keeps, clears, sets or flips each)")
    ap.add_argument("--committee", type=int, default=0, help="with --build: up to so many second machines, and the story that splits them most is asked")
    ap.add_argument("--plan", action="store_true", help="the questions kept for the check include those about the unseen reads")
    ap.add_argument("--build", type=int, default=0, help="the second machine is looked for with a story of at most so many symbols that the solver writes itself, not in a pool")
    ap.add_argument("--tests", action="store_true", help="with --guards: also moves by a test of one cell (reads at least a value)")
    ap.add_argument("--guards", action="store_true", help="moves that read the first number (a counter tested for zero)")
    ap.add_argument("--frugal", action="store_true", help="one question per second machine; the check up to the first wrong answer")
    ap.add_argument("--explore", action="store_true", help="the reads no story taught on ends at are asked about")
    ap.add_argument("--reserve", type=int, default=0, help="so many of the questions are kept for the last check")
    ap.add_argument("--shorten", action="store_true", help="a long story answered wrongly is cut to where the machine first goes wrong")
    ap.add_argument("--after", default="", help="a file of results so far: the families in it are not run again")
    a = ap.parse_args()
    if a.engine:
        cells.ENGINE = a.engine
    if a.part:
        cells.PART = a.part
    if a.alike:
        cells.ALIKE = True
    if a.zlong:
        cells.ZLONG = a.zlong
    if a.room:
        cells.Warm.ROOM = a.room
    names = sorted(d for d in os.listdir(a.folder) if os.path.exists(os.path.join(a.folder, d, "family.py")))
    print(f"{len(names)} sealed families in {a.folder}", flush=True)
    done = set()
    if a.after and os.path.exists(a.after):  # taken up after a stop: the families already written there are skipped
        done = {line.split(" ")[0] for line in open(a.after) if line[:2].isdigit()}
    for d in names:
        if d in done:
            continue
        path = os.path.join(a.folder, d, "family.py")
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]
        out = mp.get_context("fork").Queue()
        p = mp.get_context("fork").Process(target=one, args=(path, out, a))
        p.start()
        p.join(a.minutes * 60)
        if p.is_alive():
            p.kill()
            print(f"{d} ({digest}): not taken within {a.minutes:.0f} minutes", flush=True)
            continue
        if out.empty():
            print(f"{d} ({digest}): the run failed", flush=True)
            continue
        r = out.get()
        if r["found"] is None:
            print(f"{d} ({digest}): nothing found; asked {r['asked']} ({r['seconds']} s)", flush=True)
        else:
            print(f"{d} ({digest}): {'NOT SURE: ' if r['sure'] is False else ''}{r['found']}; asked {r['asked']}; length 20 / 100 / 500: "
                  f"{r[20]:.1f} / {r[100]:.1f} / {r[500]:.1f} % (the commonest answer: {r['most20']:.0f} / {r['most100']:.0f} / "
                  f"{r['most500']:.0f} %) ({r['seconds']} s)", flush=True)


if __name__ == "__main__":
    main()
