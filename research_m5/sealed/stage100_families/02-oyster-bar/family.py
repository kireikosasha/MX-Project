"""Oyster bar: which ran short more often, oysters or lemons?

The bar starts the night with no opened oysters and no lemon wedges on the
ice. Each token is one event at the counter. "shuck" means the shucker opens
one oyster and puts it on the ice. "lemon" means one lemon wedge is cut and
put on the ice. "slurp" means a guest asks for an oyster: if there is no
oyster on the ice, the guest goes without and that counts as one oyster
shortage (no lemon is taken); otherwise the guest takes one oyster, and also
takes one lemon wedge if there is any, but if there is no wedge left that
counts as one lemon shortage. Oysters and wedges stay on the ice until taken,
so either pile can grow without limit. At closing the answer is "oysters" if
there were more oyster shortages than lemon shortages, "lemons" if there were
more lemon shortages, and "even" if the two counts are equal.
"""

ALPHABET = ["shuck", "lemon", "slurp"]


def answer(seq):
    oysters = 0
    lemons = 0
    oyster_short = 0
    lemon_short = 0
    for tok in seq:
        if tok == "shuck":
            oysters += 1
        elif tok == "lemon":
            lemons += 1
        elif tok == "slurp":
            if oysters == 0:
                oyster_short += 1
            else:
                oysters -= 1
                if lemons > 0:
                    lemons -= 1
                else:
                    lemon_short += 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if oyster_short > lemon_short:
        return "oysters"
    if lemon_short > oyster_short:
        return "lemons"
    return "even"
