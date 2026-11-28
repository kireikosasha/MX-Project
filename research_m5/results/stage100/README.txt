Stage 100: what the search lacks. Post-hoc, on three rules of pool 99 that fit the language of lists.py and were not
found by any code in the blind run (01 cider press, 11 candle factory, 05 mushroom farm). The code is 1004ef4 unchanged;
every script here imports it and adds clauses to the formulas of one layer. 300 stories of length 1-4, up to 40
questions, one core. In the logs the lines 'none cheaper than N' are left out.

hand99.py     the true machines built by hand from the rules, each checked against its rule on 2000 random stories
core99.py     whether the space of a layer holds a hand-built machine (the numbers are named in the order they first
              leave 0, so every renaming is tried); writes the renaming the space holds
sketch.py     the search inside a sketch taken from a machine: who touches what, no values (--level full, moves, parts,
              share; --plain: the same layer without a sketch)
memory.py     every symbol takes a list of commands remembered from machines of other pools, or is said freely
              (at most --free symbols)
petri.py      every symbol is a transition: --level 0 one command, a guard of 'enough' only; 1 a command may read what
              it changes, and make a whole move; 2 and a second command. --rows: the formulas hold only as many commands
              as the level allows. Without --key: all the layers of lists.py. --nets 2,3: one layer for every number of
              numbers (whole moves and small numbers together)
motifs.py     how often the list of commands of one symbol repeats from rule to rule (motifs.txt)
pure.py       how many symbols of the machines found are plain transitions (pure.txt)
sketches/     sketches written by hand before hand99.py (mushroom.py and bobsled.py name the numbers in an order the
              space does not hold, or need a start above 0: their runs found nothing, logs/bobsled_*, mushroom_moves)

logs/ (rule_what.txt), all in the layer of the true machine unless said:
  *_plain     no sketch                                   cider, candle: nothing in 1260 s; mushroom: a wrong machine
  *_full      the whole sketch                            right machine at 4, 9, 8 s; sure at 6, 18, 12 s
  cider_moves only who moves which numbers                right machine at 108 s, sure at 143 s
  cider_share only pairs of symbols with no part in common nothing in 600 s
  cider_memory1  memory of other pools, one symbol free   nothing in 600 s
  cider_net0, cider_r0 (--rows)   level 0                 right machine at 47 and 81 s, sure at 214 and 91 s
  candle_net1, candle_r1 (--rows) level 1                 right machine at 113 s, sure at 188 s; sure at 137 s
  mushroom_net2, mushroom_r2 (--rows) level 2             nothing in 720 s
  cider_net1, cider_net2          levels 1 and 2 on the cider press: wrong machines (stopped by hand)
  *_petri1, *_petri2              level 0 with one or two symbols said freely: wrong machines (stopped by hand)
  cider_all0, cider_allr0, candle_all0, candle_all1   all 22 layers: nothing in 4-6 minutes (stopped by hand, or 360 s)
  *_nets1, mushroom_nets2, olive_nets1   one layer for every number of numbers: too big, std::bad_alloc (stopped by hand)
