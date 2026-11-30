# held-out dream programs as rules for progs.py: programs of the prior never dreamt in training (another seed), with
# at least one number moved and not shown that matters, each a family.py that runs the pickled program
import sys, os, random, pickle
code, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
sys.path.insert(0, code)
import intuit
rng = random.Random(9999)
k = 0
while k < n:
    r = intuit.dream(rng)
    if r is None: continue
    x, numeric, K, ops, hint, m, tr = r
    hidden = [i for i in range(1 if hint else 0, m.K) if ops[:, i, 1:].any()]
    if K < 2 or not hidden or len(m.syms) < 3: continue
    d = os.path.join(out, f"{k:02d}-dream")
    os.makedirs(d, exist_ok=True)
    pickle.dump(m, open(os.path.join(d, "prog.pkl"), "wb"))
    open(os.path.join(d, "family.py"), "w").write(f'''import os, pickle, sys
sys.path.insert(0, {code!r})
import progs
M = pickle.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "prog.pkl"), "rb"))
ALPHABET = list(M.syms)
def answer(seq):
    return M.run(list(seq))
''')
    open(os.path.join(d, "program.txt"), "w").write(f"K={K} numeric={numeric} price={m.price()}\n{m}\n")
    k += 1
