"""Hand-built machines of lists.py for rules of pool 99, checked against the rule, pickled for sketch.py.
python3 hand99.py M5 FAMILIES OUT"""
import importlib.util, pickle, random, sys
sys.path.insert(0, sys.argv[1])
import lists
N_ = (None,)
M = {
 "05-mushroom-farm": dict(key=(3, (2,), 0, 0, 2, True), kinds=["count"] * 3, sizes=[1], init=(0, 0, 0), oread=[],
    otab={(0, 0, 0): "\0"}, num={"\0": [(2, 1, 0)]},
    rows=[[([], (0, 1, 0), N_, None)],
          [([(4, 0)], (1, 0, 0), N_, None), ([(1, 1)], (0, -1, 0), N_, None)],
          [([(0, 1)], (-1, 0, 0), N_, None)],
          [([(0, 1), (1, 1)], (0, -1, 1), N_, None)]]),
 "11-candle-factory": dict(key=(3, (2,), 1, 0, 0, True), kinds=["count"] * 3, sizes=[2], init=(0, 0, 0), oread=[],
    otab={(0, 0, 0): "\0"}, num={"\0": [(2, 1, 0)]},
    rows=[[([], (1, 0, 0), N_, None)],
          [([], (0, 0, 0), (1,), None)],
          [([(3, 1)], (0, 0, 0), ("next",), ("pour", 0, 1, 1))],
          [([(1, 1)], (0, -1, 1), N_, None)]]),
 "01-cider-press": dict(key=(3, (2,), 0, 0, 2, True), kinds=["count"] * 3, sizes=[1], init=(0, 0, 0), oread=[],
    otab={(0, 0, 0): "\0"}, num={"\0": [(2, 1, 0)]},
    rows=[[([], (1, 0, 0), N_, None)],
          [([(0, 1)], (-1, 0, 0), N_, None)],
          [([(0, 1)], (-1, 1, 0), N_, None)],
          [([(7, 1)], (0, -2, 1), N_, None)]]),
}
for name, d in M.items():
    spec = importlib.util.spec_from_file_location("family", f"{sys.argv[2]}/{name}/family.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    syms = list(mod.ALPHABET)
    m = lists.ListMachine(syms, d["key"], d["kinds"], d["sizes"], d["rows"], d["oread"], d["otab"], d["num"], d["init"], 0)
    rng = random.Random(5)
    bad = 0
    for _ in range(2000):
        w = [rng.choice(syms) for _ in range(rng.randint(1, 60))]
        bad += m.run(w) != str(mod.answer(w))
    print(name, "wrong on", bad, "of 2000 |", m)
    pickle.dump(m, open(f"{sys.argv[3]}/{name}.pkl", "wb"))
