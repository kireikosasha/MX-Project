"""Yacht marina harbour master.

The marina starts empty with its harbour mouth open and nobody waiting outside.
Read the tokens in order. "arrive": a yacht comes in; if the harbour is open it
moors at a berth, but if the harbour is closed it must wait outside the mouth.
"depart": if the harbour is open and at least one yacht is moored, one moored
yacht sails away; otherwise (harbour closed, or no yacht moored) nothing happens,
and waiting yachts never depart. "gale": the harbour mouth closes (no effect if
already closed). "calm": the harbour mouth opens and every yacht waiting outside
comes in and moors at once, so nobody is waiting any more (no effect if already
open). The answer is the number of yachts moored in the marina after the last
token, written as a decimal string (yachts still waiting outside do not count).
"""

ALPHABET = ["arrive", "depart", "gale", "calm"]


def answer(seq):
    moored = 0
    waiting = 0
    is_open = True
    for tok in seq:
        if tok == "arrive":
            if is_open:
                moored += 1
            else:
                waiting += 1
        elif tok == "depart":
            if is_open and moored > 0:
                moored -= 1
        elif tok == "gale":
            is_open = False
        elif tok == "calm":
            if not is_open:
                is_open = True
                moored += waiting
                waiting = 0
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(moored)
