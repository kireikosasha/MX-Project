"""Hand-built machines of lists.py for rules of pool 100 (opened), checked against the rule on random stories.
python3 hand100.py M5 FAMILIES OUT"""
import importlib.util, pickle, random, sys
sys.path.insert(0, sys.argv[1])
import lists
N_ = (None,)
num = {"\0": [(2, 1, 0)]}
M = {
 # stock a, line b, sold c; x = raining
 "07-fireworks-stand": dict(key=(3, (2,), 1, 0, 0, True), sizes=[2], otab={(0, 0, 0): "\0"},
    rows=[[([(3, 0), (1, 1)], (0, -1, 1), N_, None), ([], (1, 0, 0), N_, None)],
          [([(3, 1)], (0, 0, 0), N_, None), ([(0, 1)], (-1, 0, 1), N_, None), ([], (0, 1, 0), N_, None)],
          [([], (0, 0, 0), (1,), ("empty", 1))],
          [([], (0, 0, 0), (0,), None)]]),
 # blanks a, keys b, waiting c; x = closed
 "11-locksmith": dict(key=(3, (2,), 0, 0, 0, True), sizes=[2], otab={(0, 0, 0): "\0"},
    rows=[[([], (1, 0, 0), N_, None)],
          [([(0, 1), (2, 1)], (-1, 0, -1), N_, None), ([(0, 1)], (-1, 1, 0), N_, None)],
          [([(3, 0), (1, 1)], (0, -1, 0), N_, None), ([(3, 0)], (0, 0, 1), N_, None)],
          [([], (0, 0, 0), ("next",), None)]]),
 # boots a, tacks b, boots and slippers c; the comparison a<c (test 5) says there is a slipper
 "10-cobbler-stall": dict(key=(3, (2,), 0, 1, 0, True), sizes=[1], otab={(0, 0, 0, 0): "\0"},
    rows=[[([], (1, 0, 1), N_, None)],
          [([], (0, 0, 1), N_, None)],
          [([], (0, 1, 0), N_, None)],
          [([(0, 1), (1, 1)], (-1, -1, -1), N_, None), ([(5, -1)], (0, 0, -1), N_, None)]]),
 # water a, growing b, barn c; test 5 = a>=3 (no layer has small numbers and whole moves together)
 "04-rice-paddy": dict(key=(3, (2,), 1, 0, 2, True), sizes=[1], otab={(0, 0, 0): "\0"},
    rows=[[([(5, 0)], (1, 0, 0), N_, None), ([(1, 1)], (0, -1, 0), N_, None)],
          [([(0, 1)], (-1, 0, 0), N_, None), ([(1, 1)], (0, -1, 0), N_, None)],
          [([(0, 1)], (0, 1, 0), N_, None)],
          [([(0, 0)], (0, 0, 0), N_, ("pour", 1, 2, 1))]]),
}
for name, d in M.items():
    spec = importlib.util.spec_from_file_location("family", f"{sys.argv[2]}/{name}/family.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    syms = list(mod.ALPHABET)
    m = lists.ListMachine(syms, d["key"], ["count"] * 3, d["sizes"], d["rows"], [], d["otab"], num, (0, 0, 0), 0)
    rng = random.Random(5)
    bad = 0
    for _ in range(3000):
        w = [rng.choice(syms) for _ in range(rng.randint(1, 100))]
        bad += m.run(w) != str(mod.answer(w))
    print(name, "wrong on", bad, "of 3000 |", m)
    pickle.dump(m, open(f"{sys.argv[3]}/{name}.pkl", "wb"))
