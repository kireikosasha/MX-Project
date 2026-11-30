"""Flea-market stall: count the sales.

A seller runs one stall at a flea market; the table and the crowd both start
empty. Read the tokens in order. "lay": the seller lays one more item out on
the table. "browse": one more person stops at the stall and stands there
browsing. "buy": if at least one person is browsing and at least one item is
on the table, one browser buys one item and walks away (one fewer item, one
fewer browser, one more sale); otherwise nothing happens. "rain": a shower
sends every browser away (the crowd drops to zero), but the items stay on the
table. The answer is the total number of sales made over the whole sequence,
written as a decimal number (for example "0", "3", "41").
"""

ALPHABET = ["lay", "browse", "buy", "rain"]


def answer(seq):
    items = 0
    crowd = 0
    sold = 0
    for tok in seq:
        if tok == "lay":
            items += 1
        elif tok == "browse":
            crowd += 1
        elif tok == "buy":
            if items > 0 and crowd > 0:
                items -= 1
                crowd -= 1
                sold += 1
        elif tok == "rain":
            crowd = 0
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(sold)
