Stage 103 on all 72 opened rules: the chain of stage 102 without --fresh (parts.py, the cross check of a sure parts.py
by nets.py for 300 s, nets.py, lists.py) with progs.py after the lists: --guarded 0.8 --progs 360 (the nets and the
lists until 1080 s, progs.py from then to 1440 s if the lists are not sure, the tables in the last 180 s before the
reserve). Code 613defe (progs.py sure after 14 checks in a row, without the last rival search added in 7859da3). Flags
in flags.txt (--guarded is given twice; the last, 0.8, holds). Four groups of 18 on four cores.

compare.txt: against stage 101 with the cross check (the stage 101 runs of open48, pool 99 and pool 100, and for the
nine rules parts.py was sure of, results/stage102/cross).

72 rules: taken 50 against 49, sure 43 against 44, silent errors 1 against 0. The silent error is the glassblowing
studio: progs.py said sure of a program right on 70 % of stories of 100 symbols after 14 checks in a row (one in about
thirty for a program so often wrong); since 7859da3 it is sure only after no rival is left on everything heard. The horse
stable lost its sure (the lists had 180 s less), the locksmith was taken (100 %, not sure). progs.py found a program
answering everything heard on four more rules (the bathhouse, the water park, the orchid nursery, the cobbler stall) but
not sure, and the machine told was another one.
