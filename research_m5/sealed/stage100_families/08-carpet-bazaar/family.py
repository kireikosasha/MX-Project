"""A carpet merchant runs a stall in the bazaar. He starts at his stall with an
empty pile of carpets and nobody waiting. Each token is one event: "rug" means a
weaver drops one more carpet on the merchant's pile; "buyer" means a customer
joins the waiting line; "tea" means the merchant leaves the stall to sit down
for tea or, if he is already away at tea, comes back to the stall; "thief"
means a thief tries to grab a carpet, and he gets away with one carpet from the
pile only if the merchant is away at tea and the pile is not empty (otherwise
nothing happens). Whenever the merchant is at his stall, including the moment
he comes back from tea, he sells carpets to the waiting buyers one at a time,
each sale taking one carpet off the pile and one buyer out of the line, until
the pile or the line is empty; while he is away at tea no sales happen, so
carpets and buyers simply accumulate. The answer is the total number of
carpets sold over the whole sequence, written as a decimal number such as "0"
or "7".
"""

ALPHABET = ["rug", "buyer", "tea", "thief"]


def answer(seq):
    pile = 0          # carpets waiting on the stall
    line = 0          # buyers waiting to be served
    at_stall = True   # False while the merchant is away at tea
    sold = 0
    for tok in seq:
        if tok == "rug":
            pile += 1
        elif tok == "buyer":
            line += 1
        elif tok == "tea":
            at_stall = not at_stall
        elif tok == "thief":
            if not at_stall and pile > 0:
                pile -= 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
        if at_stall and pile and line:
            n = min(pile, line)
            pile -= n
            line -= n
            sold += n
    return str(sold)
