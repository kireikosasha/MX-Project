"""A violin maker's workshop: count the violins sold.

The workshop starts with an empty bench, a cold empty varnish pot, an empty
shelf and nothing sold.  Read the tokens in order.  "spruce": a new carved
body is put on the bench (the bench holds any number of bodies).  "boil": the
varnish pot is refilled to exactly 2 coats, whatever was left in it.
"varnish": if the pot holds at least one coat and the bench holds at least one
body, one body is varnished, using one coat, and moves from the bench to the
shelf as a finished violin; otherwise nothing happens (no varnish is used).
"buyer": if the shelf holds at least one finished violin, the buyer takes one
and it counts as sold; otherwise the buyer leaves empty-handed and nothing
changes.  The answer is the total number of violins sold, written as a decimal
number (for example "0" or "3").
"""

ALPHABET = ["spruce", "boil", "varnish", "buyer"]


def answer(seq):
    bench = 0
    pot = 0
    shelf = 0
    sold = 0
    for tok in seq:
        if tok == "spruce":
            bench += 1
        elif tok == "boil":
            pot = 2
        elif tok == "varnish":
            if pot > 0 and bench > 0:
                pot -= 1
                bench -= 1
                shelf += 1
        elif tok == "buyer":
            if shelf > 0:
                shelf -= 1
                sold += 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(sold)
