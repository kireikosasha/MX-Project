# the faster prune gives the very same dreams as the code that made the training set
import sys, random, importlib.util, numpy as np
def mod(path):
    sys.path.insert(0, path); spec = importlib.util.spec_from_file_location("intuit_" + str(abs(hash(path))), path + "/intuit.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.path.pop(0); return m
a, b = mod(sys.argv[1]), mod(sys.argv[2])
import time
for M in (a, b):
    rng = random.Random(5); t = time.time(); out = [M.dream(rng) for _ in range(300)]; M.out, M.t = out, time.time() - t
same = all((x is None and y is None) or (np.array_equal(x[0], y[0]) and np.array_equal(x[3], y[3]) and x[2] == y[2]) for x, y in zip(a.out, b.out))
print("same dreams:", same, f"| {a.t / 3:.1f} ms -> {b.t / 3:.1f} ms a dream")
