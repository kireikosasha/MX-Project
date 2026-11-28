Stage 101: nets.py, the search of nets of transitions before lists.py.

nets.py (in research_m5/) searches the same formulas as lists.py with what a net of transitions does not say taken out:
level 0 - one command per symbol, its guard only 'enough' (a count above 0, or at least k where exactly k are taken);
level 1 - also 'fewer than k' of a count the command adds to, a switch it sets, a whole move;
level 2 - one symbol may have a second command. sealed_run.py --nets runs it before lists.py.

logs_alone/       nets.py by itself on four rules of pool 99 (opened): python nets.py FAMILY/family.py --minutes 10
pool99_open/      the whole pipeline of 9619a94 with --lists --nets on the twelve rules of pool 99, after they were opened
                  (results.txt, flags.txt, asks.txt = what parts.py / nets.py / lists.py asked and found)
open48/           the same pipeline on the 48 opened rules of pools 93, 95, 97, 98 (results.txt, flags.txt, asks.txt)
petri_prototype.py the prototype nets.py grew from (the search inside one layer or over all layers, flags below)
logs_prototype/   runs of the prototype on cider press, candle factory, mushroom farm, kite festival (pool 99):
                  _all = over all 22 layers (else the layer of the right machine only), the digit = the level;
                  _any = --any (the first machine of a layer at any price), _t = --tight ('at least k' only where k
                  are taken), _u = --any --tight --round 30 --numeric --one2 (all of it, as in nets.py), _r = --rows
