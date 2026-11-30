"""Noodle bar: which noodle is winning the night.

A noodle bar has a chalkboard naming the house special, which reads "ramen"
when the evening starts. Each token is one event at the counter, read in order:
"ramen" or "udon" means a guest orders that noodle, and "chalk" means the cook
wipes the chalkboard and writes the other noodle as the special (ramen becomes
udon, udon becomes ramen). The bar keeps a tally for each noodle: an order of
the noodle that is the special at that moment adds 2 points to that noodle,
while an order of the noodle that is not the special adds 1 point to it. After
the last token the answer is the noodle with more points ("ramen" or "udon"),
or "tie" if both have the same number of points.
"""

ALPHABET = ["ramen", "udon", "chalk"]


def answer(seq):
    special = "ramen"
    lead = 0  # ramen points minus udon points
    for tok in seq:
        if tok == "chalk":
            special = "udon" if special == "ramen" else "ramen"
        elif tok == "ramen":
            lead += 2 if special == "ramen" else 1
        elif tok == "udon":
            lead -= 2 if special == "udon" else 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if lead > 0:
        return "ramen"
    if lead < 0:
        return "udon"
    return "tie"
