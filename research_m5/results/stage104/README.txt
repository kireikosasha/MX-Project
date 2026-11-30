Stage 104, intuition from dreams (intuit.py with progs.py --intuit), on eight opened rules (the bathhouse, the pinball
arcade, the marble workshop of pool 100; the violin workshop of pool 101; the olive mill, the comic shop, the cider press
of pool 99; the border checkpoint of pool 100): progs.py alone, explain only (300 short stories and 10 long), 6 minutes,
with the sketch of the network and without, four at a time on four cores.
first/: the first sketch shape (16 ahead of the others, touches below 0.15 and moves below 0.04 ruled out); the run was
stopped after the first rules: the bathhouse was found in 124 s without the sketch and not in 360 s with it.
safe/: touches below 0.1 ruled out, no move ruled out, 6 ahead: the same two of eight found either way (the bathhouse
272 / 284 s, the olive mill 73 / 75 s).
v2/: the second network (the numbers behind every step taught too, the numbers not shown in their best-fitting order)
and its guesses given to the solver as phases: the same two (the bathhouse 125 / 118 s, the olive mill 71 / 74 s).
teach_v1.log, teach_v2.log: the teaching (held-out dreams: touch, whole sketch, K, and for v2 the numbers per step
after the matching); calibration_v1.txt: what ruling out the unlikely touches would cost on held-out dreams.
