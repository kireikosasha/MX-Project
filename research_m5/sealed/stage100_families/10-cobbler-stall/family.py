"""A cobbler's stall through one working day. The cobbler starts with an empty
shelf and no tacks. Each "boot" token is a customer leaving a boot that needs a
new sole (one more boot waiting); each "slipper" token is a customer leaving a
slipper that needs stitching (one more slipper waiting); each "tacks" token is
the supplier bringing one packet of tacks (one more packet in stock). On each
"mend" token the cobbler finishes exactly one job if he can: if at least one
boot is waiting and at least one packet of tacks is in stock, he resoles a boot,
using up that packet (one boot and one packet fewer); otherwise, if at least one
slipper is waiting, he stitches a slipper (one slipper fewer, no tacks used);
otherwise he does nothing. The answer is the total number of items (boots plus
slippers) still waiting on the shelf after the last token, written as a decimal
number such as "0" or "7".
"""

ALPHABET = ["boot", "slipper", "tacks", "mend"]


def answer(seq):
    boots = 0
    slippers = 0
    tacks = 0
    for tok in seq:
        if tok == "boot":
            boots += 1
        elif tok == "slipper":
            slippers += 1
        elif tok == "tacks":
            tacks += 1
        elif tok == "mend":
            if boots > 0 and tacks > 0:
                boots -= 1
                tacks -= 1
            elif slippers > 0:
                slippers -= 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(boots + slippers)
