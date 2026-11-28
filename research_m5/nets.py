"""A machine of quantities as a net of transitions (stage 101).

lists.py says a machine as lists of guarded commands, and the guard of a command is chosen apart from what the command
does. So the solver has to guess, for every symbol at once, what it reads and what it moves, and a rule that fits the
language at a price of 28 is not found in twenty minutes; told only who touches what, it is found in seconds
(results/stage100). A person's rule of quantities is mostly simpler than a list: a symbol takes so many from some piles
and puts so many on others, and does nothing when a pile it takes from holds too few. That is a transition of a Petri
net (Petri 1962), and everything the stages 92-99 added one by one is a known kind of arc: a step by k is the weight of
an arc, 'fewer than k' the capacity of a place, 'pour' and 'empty' the transfer and reset arcs, 'else' a priority.

Here the same formulas of lists.py are searched, with what a net does not say taken out. Nothing is added to the
language: every machine found here is a machine of lists.py. Three levels, each holding the one before:

  0  a symbol has one command; its guard only says 'there is enough': a count above 0, or at least k where the
     command takes exactly k (the weight of an arc). No 'empty', no 'fewer than', no switch, no whole move.
  1  a command may also read what it changes: 'fewer than k' of a count it adds to (a capacity), a switch it sets;
     and it may make a whole move.
  2  one symbol may have a second command, done when the first is not.

The display reads what it reads in lists.py. The first machine of a layer is looked for at any price, so a layer that
holds none is dropped after one call; where the answers hold numbers, only layers that show numbers are searched. A
level is given so many seconds; when none of its machines is sure the next goes on with everything heard, and after
the last the caller goes on to lists.py with the time left.

    python nets.py FAMILY/family.py [--asks 40] [--seed 0] [--minutes 10]
"""
import argparse, importlib.util, random, time
import guarded, lists

LEVELS = (0, 1, 2)
TIME = (150, 300, 300)  # seconds a level is given at most
ROUND = 30  # seconds a round may take once a machine answers everything heard (guarded.ROUND while a level is searched)


class NetSpace(lists.ListSpace):
    """The machines of one layer of lists.py that are nets of the level."""
    level = 0
    free = True  # (the first machine of a layer at any price)

    def add(self, nodes):
        if not getattr(self, "net", False):
            self.net = True
            self.restrict()
        super().add(nodes)

    def restrict(self):
        f, N, S, T, A, level = self.f, self.N, self.S, self.T, self.A, self.level
        for x in range(A):
            for r in range(lists.ROWS):
                L = self.L[x][r]
                for t in range(T):
                    if t < N:
                        f.add([-L[t][0]])  # (no 'below 0', no 'is 0')
                        f.add([-L[t][1]])
                        f.add([-L[t][2], self.KD[t][1]])  # ('above 0' of a count only)
                    elif t >= self.R:
                        i, k = self.QT[t - self.R]
                        f.add([-L[t][1], self.D[x][r][i][self.DV.index(-k)]])  # ('at least k' where k are taken)
                        f.add([-L[t][0]] + ([self.D[x][r][i][j] for j, d in enumerate(self.DV) if d > 0] if level else []))
                        # ('fewer than k' of a count the command adds to, from level 1)
                    elif t < N + len(S):
                        for v in L[t]:  # (a switch the command sets, from level 1)
                            f.add([-v] + ([-self.E[x][r][t - N][0]] if level else []))
                    else:
                        for v in L[t]:  # (no comparison in a guard)
                            f.add([-v])
                if not level:
                    for s in range(len(S)):
                        f.add([self.E[x][r][s][0]])
                    if self.W:
                        f.add([self.M[x][r][0]])
        if lists.ROWS > 1:  # (a second command for one symbol at most)
            for x in range(A):
                for y in range(x + 1, A):
                    f.add([-self.U[x][1], -self.U[y][1]])


class Nets(lists.Lists):
    def __init__(self, level):
        self.level = level
        self.kind = type(f"NetSpace{level}", (NetSpace,), {"level": level})

    def keys(self, wordy):
        ks = super().keys(wordy)
        return [k for k in ks if k[5]] if wordy else ks

    def space(self, H, key, nodes, guess=False, low=0, avoid=None):
        return self.kind(H, key, nodes, avoid=avoid, guess=guess, low=low)


def forget(H):
    """What a family kept of its search on H (its solvers, bounds and machines); the stories heard stay."""
    for sp in getattr(H, "spaces", {}).values():
        sp.delete()
    for x in ("active", "low", "kept", "spaces", "t0", "slow", "used", "soft", "spent"):
        if hasattr(H, x):
            delattr(H, x)


def learn(syms, oracle, data, rng, asks=40, deadline=None, H=None, log=lambda *a: None, per=guarded.PER, cap=0,
          short=guarded.SHORT, levels=LEVELS, times=TIME):
    """The levels in turn, each as guarded.learn with its family, on everything heard so far and with the questions
    left. The machine of the first level that is sure; else the machine of the lowest level that answers everything
    heard at the end (not sure), or None. Also what was asked, H, and the level of the machine."""
    deadline = deadline or time.time() + 600
    asked, found = 0, []
    rows, round_ = lists.ROWS, guarded.ROUND
    for level, seconds in zip(levels, times):
        if time.time() + 20 > deadline or asked >= asks:
            break
        if H is not None:
            forget(H)
        lists.ROWS, guarded.ROUND = (2 if level >= 2 else 1), ROUND
        try:
            m, k, H = guarded.learn(syms, oracle, data, rng, asks - asked, min(deadline, time.time() + seconds), H,
                                    lambda *x: log(f"  [{level}]", *x), per, cap, short, family=Nets(level))
        finally:
            if H is not None:
                forget(H)
            lists.ROWS, guarded.ROUND = rows, round_
        asked += k
        log(f"level {level}: {'nothing' if m is None else 'sure' if m.sure else 'not sure'}, asked {k}")
        if m is not None:
            m.level = level
            if m.sure:
                return m, asked, H, level
            found.append(m)
    for m in found:  # (the lowest level first: what it said stood the questions of the levels after it)
        if not guarded.wrong(m, H):
            m.sure = False
            return m, asked, H, m.level
    return None, asked, H, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("family")
    ap.add_argument("--asks", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    spec = importlib.util.spec_from_file_location("family", a.family)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    syms, answer = list(mod.ALPHABET), mod.answer
    oracle = lambda w: str(answer(list(w)))
    rng = random.Random(a.seed)
    data = [(w, oracle(w)) for w in (tuple(rng.choice(syms) for _ in range(rng.randint(1, 4))) for _ in range(300))]
    t0 = time.time()
    m, asked, H, level = learn(syms, oracle, data, rng, a.asks, t0 + a.minutes * 60,
                               log=(lambda *x: None) if a.quiet else (lambda *x: print(*x, flush=True)))
    if m is None:
        print(f"nothing found; asked {asked}; {time.time() - t0:.0f} s")
        return
    print(f"{'' if m.sure else 'NOT SURE: '}level {level}: {m}; asked {asked}; {time.time() - t0:.0f} s")
    for L in (20, 100, 500):
        tr = random.Random(1000 + L)
        seqs = [[tr.choice(syms) for _ in range(L)] for _ in range(300)]
        print(L, 100 * sum(m.run(s) == oracle(s) for s in seqs) / 300, "%")


if __name__ == "__main__":
    main()
