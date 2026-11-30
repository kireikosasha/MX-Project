"""Ice fishing on a frozen lake.

An angler works the ice and the tokens are read one by one, starting with no
open holes and no fish on the ice. "drill" cuts one new hole, so the number of
open holes goes up by one (it has no upper limit). "freeze" means one open hole
skins over and closes, so the number of open holes goes down by one, but never
below zero. "storm" is a blizzard that freezes every open hole at once, so the
number of open holes drops to zero. "bite" is a fish taking the bait: if at
least one hole is open, the fish is pulled up and the catch grows by one; if no
hole is open, the bite is lost and nothing changes. The answer is the total
number of fish caught after the whole sequence, written as a decimal number
(for example "0" or "7").
"""

ALPHABET = ["drill", "freeze", "storm", "bite"]


def answer(seq):
    holes = 0
    fish = 0
    for tok in seq:
        if tok == "drill":
            holes += 1
        elif tok == "freeze":
            if holes > 0:
                holes -= 1
        elif tok == "storm":
            holes = 0
        elif tok == "bite":
            if holes > 0:
                fish += 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(fish)
