"""A locksmith's shop, read one event at a time.

The shop starts open, with no key blanks on the shelf, no cut keys in the
tray and nobody waiting. "blank": a supplier drops one more key blank on the
shelf. "cut": if the shelf holds at least one blank, the locksmith cuts one
into a key (the shelf loses one blank) and the new key goes straight to the
client who has waited longest, who leaves with it, or into the tray if nobody
is waiting; with an empty shelf "cut" does nothing. "client": a client walks
in wanting a key; if the door sign reads closed they turn around and nothing
changes; if it reads open they take a key from the tray when there is one,
and otherwise join the end of the waiting line. "sign": the locksmith flips
the door sign (open becomes closed, closed becomes open); clients already
inside keep waiting and keys keep being cut while it is closed. The answer is
the number of clients still waiting at the end, written as a decimal string
such as "0" or "3".
"""

ALPHABET = ["blank", "cut", "client", "sign"]


def answer(seq):
    blanks = 0      # blanks on the shelf (unbounded)
    keys = 0        # cut keys in the tray (unbounded)
    waiting = 0     # clients in the waiting line (unbounded)
    is_open = True  # door sign

    for tok in seq:
        if tok == "blank":
            blanks += 1
        elif tok == "cut":
            if blanks > 0:
                blanks -= 1
                if waiting > 0:
                    waiting -= 1
                else:
                    keys += 1
        elif tok == "client":
            if is_open:
                if keys > 0:
                    keys -= 1
                else:
                    waiting += 1
        elif tok == "sign":
            is_open = not is_open
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(waiting)
