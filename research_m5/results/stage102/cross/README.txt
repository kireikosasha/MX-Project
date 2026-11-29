Stage 102, the cross check (sealed_run.py --cross 300, with --parts --guarded --nets): when parts.py is sure, nets.py
looks, on everything heard, for a machine of its own for at most 300 s; a story after which the two show different
things is asked, and parts.py stays sure only if it answers every such story rightly. If parts.py was wrong, the net
that showed it goes on in the place of a new search of nets.

Run on the nine opened rules parts.py was sure of in stage 101 (seven of the 48 of pools 93, 95, 97, 98; the cobbler
stall and the reindeer herd of pool 100), three groups of three on three cores, flags in flags.txt. On every other rule
--cross does nothing, so their results are those of stage 101.
results.txt: the results; asks.txt: what was asked (stderr). The run of the cobbler stall was cut off by a restart of
the machine and run again alone after the net that showed parts.py wrong was kept for the chain (the line of the first
run, 'parts.py wrong, 14 s', is not kept).
