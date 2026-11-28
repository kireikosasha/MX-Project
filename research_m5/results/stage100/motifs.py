"""How often the list of commands of one symbol repeats from rule to rule (the machines of lists.py found so far).
A list is taken up to the names of its numbers and switches (named in the order they come in the list).
python3 motifs.py M5CODE M5REPO RESULTS... -- MACHINEFOLDER... [--hand FOLDER]"""
import collections, os, pickle, re, sys
sys.path.insert(0, sys.argv[1])
import lists
M5 = sys.argv[2]
rest = sys.argv[3:]
cut = rest.index("--")
results, folders = rest[:cut], rest[cut + 1:]
taken = {}
for f in results:
    for line in open(f):
        m = re.match(r"(\d\d-[\w-]+) ", line)
        acc = re.search(r"length 20 / 100 / 500: ([\d.]+) / ([\d.]+) / ([\d.]+)", line)
        if m and acc:
            taken[m.group(1)] = float(acc.group(2)) >= 95
pool = {}
for p in ("93", "95", "97", "98", "99"):
    for n in os.listdir(f"{M5}/sealed/stage{p}_families"):
        pool[n] = p


def motif(m, a):
    """The list of symbol a as words, the same whatever its numbers and switches are called: of all the ways to name
    them (A, B, C, D; X, Y) the one whose words come first."""
    import itertools
    N, nS = m.N, len(m.sizes)
    used, usw = [], []
    for g, d, e, w in m.rows[a]:
        for t, v in g:
            if t < N:
                used.append(t)
            elif t < N + nS:
                usw.append(t - N)
            elif t < m.R:
                used.extend(m.P[t - N - nS])
            else:
                used.append(m.QT[t - m.R][0])
        used.extend(i for i in range(N) if d[i])
        usw.extend(s for s in range(nS) if e[s] is not None)
        if w is not None:
            used.extend(i for i in w[1:3] if isinstance(i, int))
    used, usw = sorted(set(used)), sorted(set(usw))
    best = None
    for p in itertools.permutations(range(len(used))):
        for q in itertools.permutations(range(len(usw))):
            nm = lambda i: "ABCD"[p[used.index(i)]] + ("" if m.kinds[i] == "count" else "~")
            sn = lambda s: "XY"[q[usw.index(s)]]
            out = []
            for g, d, e, w in m.rows[a]:
                gs = []
                for t, v in g:
                    if t < N:
                        gs.append(f"{nm(t)}{'<0' if v < 0 else '=0' if v == 0 else '>0'}")
                    elif t < N + nS:
                        gs.append(f"{sn(t - N)}={v}")
                    elif t < m.R:
                        i, j = m.P[t - N - nS]
                        x, y, v = (nm(i), nm(j), v) if nm(i) < nm(j) else (nm(j), nm(i), -v)
                        gs.append(f"{x}{'<' if v < 0 else '=' if v == 0 else '>'}{y}")
                    else:
                        i, k = m.QT[t - m.R]
                        gs.append(f"{nm(i)}{'>=' if v else '<'}k")
                es = []
                if w is not None:
                    names = [nm(i) for i in w[1:3] if isinstance(i, int)]
                    if w[0] == "even":
                        names.sort()
                    es.append(w[0] + " " + " ".join(names) + ("-" if w[0] == "pour" and w[3] < 0 else ""))
                es += sorted(f"{nm(i)}{'+' if d[i] > 0 else '-'}{'1' if abs(d[i]) == 1 else 'k'}" for i in range(N) if d[i])
                es += sorted(f"{sn(s)}:{'on' if e[s] == 'next' else e[s]}" for s in range(nS) if e[s] is not None)
                out.append((" & ".join(sorted(gs)) or "always") + " -> " + (", ".join(es) or "nothing"))
            s = " ; ".join(out) or "nothing"
            if best is None or s < best:
                best = s
    return best


rules = {}
for d in folders:
    for f in sorted(os.listdir(d)):
        if not f.endswith(".pkl"):
            continue
        name = f[:-4].replace(".in", "")
        try:
            m = pickle.load(open(f"{d}/{f}", "rb"))
        except Exception:
            continue
        if not isinstance(m, lists.ListMachine) or name not in pool:
            continue
        if "hand" not in d and not taken.get(name, False):
            continue
        rules[name] = (pool[name], [motif(m, a) for a in range(len(m.syms))], m)
print(len(rules), "machines of lists.py (taken, or built by hand):", collections.Counter(p for p, _, _ in rules.values()))
freq = collections.Counter(x for _, ms, _ in rules.values() for x in ms)
inrules = collections.Counter(x for _, ms, _ in rules.values() for x in set(ms))
print(len(freq), "different lists among", sum(freq.values()), "symbols; the commonest:")
for x, k in freq.most_common(14):
    print(f"  {k:3d} (in {inrules[x]:2d} rules)  {x}")
print("lists met once:", sum(1 for k in freq.values() if k == 1))
out = collections.Counter()
per = collections.defaultdict(list)
for name, (p, ms, m) in sorted(rules.items(), key=lambda x: (x[1][0], x[0])):
    lib = {x for n2, (p2, ms2, _) in rules.items() if p2 != p for x in ms2}
    new = [x for x in ms if x not in lib]
    out[len(new)] += 1
    per[p].append(len(new))
    print(f"{p} {name:22s} symbols {len(ms)}, lists not met in other pools {len(new)}: {new}")
print("rules by the number of lists not met in other pools:", dict(sorted(out.items())))
print({p: v for p, v in per.items()})
