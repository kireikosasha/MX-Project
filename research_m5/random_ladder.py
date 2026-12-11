"""Random tasks of three kinds of memory (stage 110): a finite state, counters, order.

The three kinds are the first steps of the ladder of formal languages as networks are usually tried on it (Deletang et
al. 2022): what a finite automaton answers; what needs a number that grows without bound; what needs the order in which
things came. Every task is drawn at random and only the ones that are what they look like are kept; they are written
after the code to be checked is frozen and are not looked at before the run.

  finite   a random automaton of 3 to 8 states over 2 or 3 letters (random_dfa.py). "yes" / "no".
  count    a random machine with 1 or 2 counters and 1 or 2 control states over 3 or 4 letters. Every (state, letter)
           adds -1, 0 or +1 to every counter and names the next state, or is forbidden. A counter below zero or a
           forbidden step is "no" for good; "yes" when every counter is zero and the state accepts; else "maybe".
           Dyck-1, Shuffle-2 and a^n b^n are machines of this kind. Kept when every counter can go up and down, two
           counters do not always move together, both states are reached, each of the three answers is at least 3 % of the answers on short stories, and on long stories kept alive every
           counter passes 4 (it does count).
  order    2 or 3 kinds of things; every letter puts a thing of one kind in, asks for a thing of one kind out, or does
           nothing (4 to 8 letters; every kind has at least one letter of each sort). Things leave from the end they
           came in at (a stack) or from the other one (a queue). Asking for a kind that is not the one at that end is
           "no" for good. The answer is either "yes" when nothing is in and "maybe" otherwise, or the kind of the
           thing that would leave next ("none" when nothing is in). Dyck-2 and Dyck-3 are tasks of this kind.

    python random_ladder.py FOLDER [--count 10] [--seed 11000]      (count tasks of each kind)
"""
import argparse, os, random
import random_dfa

LETTERS = "abcdefgh"


def count_rule(k, table, accept):
    def answer(seq):
        q, c = 0, [0] * k
        for t in seq:
            step = table[q][LETTERS.index(t)]
            if step is None:
                return "no"
            add, q = step
            c = [x + d for x, d in zip(c, add)]
            if min(c) < 0:
                return "no"
        return "yes" if not any(c) and accept[q] else "maybe"
    return answer


def order_rule(roles, queue, show):
    def answer(seq):
        tape = []
        for t in seq:
            what, kind = roles[LETTERS.index(t)]
            if what == "in":
                tape.append(kind)
            elif what == "out":
                if not tape or tape[0 if queue else -1] != kind:
                    return "no"
                tape.pop(0 if queue else -1)
        if show:
            return "ABC"[tape[0 if queue else -1]] if tape else "none"
        return "maybe" if tape else "yes"
    return answer


def sink(rule, syms, w, rng, tries=3, deep=6):
    y = rule(w)
    for _ in range(tries):
        v = list(w)
        for _ in range(deep):
            v.append(rng.choice(syms))
            if rule(v) != y:
                return False
    return True


def alive(rule, syms, n, rng):
    w = []
    for _ in range(n):
        ok = [s for s in syms if not sink(rule, syms, w + [s], rng)]
        w.append(rng.choice(ok or syms))
    return w


def draw_count(i, seed):
    q, k, s = 1 + i % 2, 1 + (i // 2) % 2, 3 + (i // 4) % 2
    for t in range(10000):
        rng = random.Random(seed + 1000 * i + t)
        table = [[None if q > 1 and rng.random() < 0.15 else
                  (tuple(rng.choice((-1, 0, 0, 1, 1)) for _ in range(k)), rng.randrange(q)) for _ in range(s)] for _ in range(q)]
        accept = [True] + [rng.random() < 0.5 for _ in range(q - 1)]
        steps = [st for row in table for st in row if st]
        if any(not any(st[0][j] > 0 for st in steps) or not any(st[0][j] < 0 for st in steps) for j in range(k)):
            continue
        if k == 2 and not any(a[0][0] * b[0][1] != a[0][1] * b[0][0] for a in steps for b in steps):
            continue  # (the two counters always move together: it is one counter)
        syms, rule = list(LETTERS[:s]), count_rule(k, table, accept)
        short = []  # (the answers after every symbol of 60 short stories, half of them random, half kept alive)
        for j in range(60):
            w = alive(rule, syms, rng.randint(1, 16), rng) if j % 2 else [rng.choice(syms) for _ in range(rng.randint(1, 16))]
            short += [rule(w[:m]) for m in range(1, len(w) + 1)]
        if min(short.count(y) for y in ("yes", "no", "maybe")) < 0.03 * len(short):
            continue
        high, states, ends = [0] * k, set(), []
        for _ in range(12):
            w = alive(rule, syms, 60, rng)
            st, c = 0, [0] * k
            for x in w:
                step = table[st][LETTERS.index(x)]
                if step is None or min(a + d for a, d in zip(c, step[0])) < 0:
                    break
                c, st = [a + d for a, d in zip(c, step[0])], step[1]
                states.add(st)
                high = [max(h, a) for h, a in zip(high, c)]
            ends.append(rule(w))
        if min(high) < 5 or len(states | {0}) < q or ends.count("no") > 3:
            continue
        return q, k, s, table, accept
    raise RuntimeError("no machine kept")


def draw_order(i, seed):
    kinds, queue, show = 2 + i % 2, (i // 2) % 2 == 1, (i // 4) % 2 == 1
    rng = random.Random(seed + 1000 * i)
    extra = rng.randrange(3) if kinds == 2 else rng.randrange(2)
    roles = [("in", j) for j in range(kinds)] + [("out", j) for j in range(kinds)]
    for _ in range(extra):
        roles.append(rng.choice([("in", rng.randrange(kinds)), ("out", rng.randrange(kinds)), ("skip", 0)]))
    rng.shuffle(roles)
    return kinds, queue, show, roles


def write(folder, count, seed):
    n = 0
    for i in range(count):
        states, k, delta, acc = random_dfa.draw(i, seed)
        n += 1
        d = os.path.join(folder, f"{n:02d}-finite-{states}-states-{k}-letters")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "family.py"), "w").write(
            f'"""A random automaton of {states} states over {k} letters (random_ladder.py, seed {seed}, number {i})."""\n'
            f"ALPHABET = {list('abc'[:k])!r}\nDELTA = {delta!r}\nACCEPT = {acc!r}\n"
            "def answer(seq):\n    q = 0\n    for t in seq:\n        q = DELTA[q][ALPHABET.index(t)]\n"
            "    return 'yes' if ACCEPT[q] else 'no'\n")
    for i in range(count):
        q, k, s, table, accept = draw_count(i, seed + 500000)
        n += 1
        d = os.path.join(folder, f"{n:02d}-count-{k}-counters-{q}-states-{s}-letters")
        os.makedirs(d, exist_ok=True)
        open(os.path.join(d, "family.py"), "w").write(
            f'"""A random machine of {k} counters and {q} control states over {s} letters (random_ladder.py, seed {seed},\n'
            f'number {i}). TABLE[state][letter] is (what is added to every counter, the next state), or None: forbidden."""\n'
            f"ALPHABET = {list(LETTERS[:s])!r}\nTABLE = {table!r}\nACCEPT = {accept!r}\n"
            "def answer(seq):\n    q, c = 0, [0] * " + str(k) + "\n    for t in seq:\n        step = TABLE[q][ALPHABET.index(t)]\n"
            "        if step is None:\n            return 'no'\n        add, q = step\n        c = [x + d for x, d in zip(c, add)]\n"
            "        if min(c) < 0:\n            return 'no'\n    return 'yes' if not any(c) and ACCEPT[q] else 'maybe'\n")
    for i in range(count):
        kinds, queue, show, roles = draw_order(i, seed + 900000)
        n += 1
        d = os.path.join(folder, f"{n:02d}-order-{'queue' if queue else 'stack'}-{kinds}-kinds-{len(roles)}-letters-{'next' if show else 'empty'}")
        os.makedirs(d, exist_ok=True)
        end = "0" if queue else "-1"
        last = ("    return 'ABC'[tape[" + end + "]] if tape else 'none'\n") if show else "    return 'maybe' if tape else 'yes'\n"
        open(os.path.join(d, "family.py"), "w").write(
            f'"""Things of {kinds} kinds kept in the order they came, leaving from the end they came in at '
            f'({"no: from the other end, a queue" if queue else "a stack"})\n(random_ladder.py, seed {seed}, number {i}). '
            f'ROLES[letter] is (in / out / skip, the kind)."""\n'
            f"ALPHABET = {list(LETTERS[:len(roles)])!r}\nROLES = {roles!r}\n"
            "def answer(seq):\n    tape = []\n    for t in seq:\n        what, kind = ROLES[ALPHABET.index(t)]\n"
            "        if what == 'in':\n            tape.append(kind)\n        elif what == 'out':\n"
            f"            if not tape or tape[{end}] != kind:\n                return 'no'\n            tape.pop({end})\n" + last)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=11000)
    a = ap.parse_args()
    write(a.folder, a.count, a.seed)
