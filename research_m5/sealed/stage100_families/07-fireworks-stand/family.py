"""Fireworks stand.

A roadside fireworks stand opens in dry weather with no crates in stock,
nobody waiting and nothing sold, and the tokens are read left to right.
"crate" means one crate of fireworks is delivered and added to stock; if
it is dry and someone is waiting, the first person in line buys it at once.
"buyer" means a customer walks up: if it is raining they go straight home
without buying; if it is dry and there is stock they buy one crate; if it
is dry and stock is empty they join the waiting line. "rain" means it starts
to rain (if it was already raining nothing changes): everyone waiting in
line goes home empty-handed, while the crates in stock stay safe under the
tarp. "sun" means the rain stops (if it was already dry nothing changes);
the stock is kept and the line is empty. The answer is the total number of
crates sold during the whole sequence, written as a decimal number.
"""

ALPHABET = ["crate", "buyer", "rain", "sun"]


def answer(seq):
    raining = False
    stock = 0
    line = 0
    sold = 0
    for tok in seq:
        if tok == "crate":
            if not raining and line > 0:
                line -= 1
                sold += 1
            else:
                stock += 1
        elif tok == "buyer":
            if raining:
                pass
            elif stock > 0:
                stock -= 1
                sold += 1
            else:
                line += 1
        elif tok == "rain":
            if not raining:
                raining = True
                line = 0
        elif tok == "sun":
            raining = False
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(sold)
