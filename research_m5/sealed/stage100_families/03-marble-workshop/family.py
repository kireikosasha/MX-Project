"""Marble workshop: count the customers who leave empty-handed.

The workshop starts with no glass rods in the pot and no marbles on the
shelf, and the tokens are read left to right as events of one working day.
"rod" means a glass rod is delivered, so the rod count goes up by one.
"melt" means the maker tries to turn one rod into a marble: if there is at
least one rod, the rods go down by one and the marbles on the shelf go up by
one; with no rods, nothing happens.  "sale" means a customer comes in for a
marble: if the shelf has at least one marble, the customer takes it (marbles
go down by one); otherwise the customer leaves empty-handed and is counted.
"chip" means a marble on the shelf is found chipped and is put back in the
pot: if the shelf has at least one marble, the marbles go down by one and the
rods go up by one; with an empty shelf, nothing happens.  The answer is the
number of customers who left empty-handed during the whole day, written as a
decimal string (for example "0" or "3").
"""

ALPHABET = ["rod", "melt", "sale", "chip"]


def answer(seq):
    rods = 0
    marbles = 0
    missed = 0
    for tok in seq:
        if tok == "rod":
            rods += 1
        elif tok == "melt":
            if rods > 0:
                rods -= 1
                marbles += 1
        elif tok == "sale":
            if marbles > 0:
                marbles -= 1
            else:
                missed += 1
        elif tok == "chip":
            if marbles > 0:
                marbles -= 1
                rods += 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(missed)
