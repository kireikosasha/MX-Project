"""Of the machines of lists.py found so far: how many symbols are plain transitions (one command, a guard that only
says 'there is enough' of counts, no switch, no whole move) and how many are not, rule by rule.
python3 pure.py M5CODE M5REPO RESULTS... -- MACHINEFOLDER..."""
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
pool = {n: p for p in ("93", "95", "97", "98", "99") for n in os.listdir(f"{M5}/sealed/stage{p}_families")}


def pure(m, a):
    rows = m.rows[a]
    if len(rows) > 1:
        return False
    for g, d, e, w in rows:
        if w is not None or any(x is not None for x in e):
            return False
        for t, v in g:
            if t < m.N:
                if v != 1 or m.kinds[t] != "count":
                    return False
            elif t >= m.R:
                if v != 1:
                    return False
            else:
                return False
    return True


out = collections.Counter()
per = collections.defaultdict(list)
tot = [0, 0]
for d in folders:
    for f in sorted(os.listdir(d)):
        if not f.endswith(".pkl"):
            continue
        name = f[:-4].replace(".in", "")
        try:
            m = pickle.load(open(f"{d}/{f}", "rb"))
        except Exception:
            continue
        if not isinstance(m, lists.ListMachine) or name not in pool or name in per["seen"]:
            continue
        if "hand" not in d and not taken.get(name, False):
            continue
        per["seen"].append(name)
        k = sum(not pure(m, a) for a in range(len(m.syms)))
        tot[0] += len(m.syms) - k
        tot[1] += len(m.syms)
        out[k] += 1
        per[pool[name]].append(k)
        print(f"{pool[name]} {name:22s} symbols {len(m.syms)}, not plain transitions {k}: "
              f"{[m.syms[a] for a in range(len(m.syms)) if not pure(m, a)]}")
print(f"plain transitions: {tot[0]} of {tot[1]} symbols")
print("rules by the number of symbols that are not plain transitions:", dict(sorted(out.items())))
print({p: v for p, v in per.items() if p != "seen"})
