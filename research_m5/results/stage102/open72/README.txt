Stage 102 on all 72 opened rules (48 of the open set, pool 99 and blind pool 100, all opened): --cross 300 (a sure
parts.py machine is checked against nets.py for 300 s; a story where they part is asked, and the one answering it
wrongly drops out) and --fresh (nets.py and lists.py start from the 300 stories taught on, not from everything parts.py
heard). Flags in flags.txt, four groups of 18 on four cores, nothing else on the machine but light checks at the
lowest priority. compare.txt sets it against the stage 101 runs of the same rules (open48, pool99_open,
blind100/blind_results.txt).

72 rules: taken 48 against 49 before, sure 40 against 45, silent errors 0 against 1. The cross check removed the one
silent error (the cobbler stall, which parts.py had called sure at 97 %) and the locksmith was taken sure; the fresh
start lost the horse stable and the jewelry workshop, the oyster bar fell to 97.3 % without sure, and the car rental
desk and the hat shop lost their sure (the questions ran out). The fresh start is dropped; the cross check is kept.
