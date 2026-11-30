"""Telegraph office backlog.

The office opens with no telegrams waiting and the line working. The tokens are
read in order: "wire" means a customer hands a telegram in at the counter, so it
is added to the pile of telegrams waiting to go out; "storm" means the line goes
down and "mend" means it is working again (a storm while it is already down, or
a mend while it is already working, changes nothing); "send" means the operator
taps the key to send one telegram from the pile, which succeeds only if the line
is working and the pile is not empty (otherwise nothing happens). The answer is
the number of telegrams still waiting on the pile when the office closes after
the last token, written as a decimal number such as "0" or "7".
"""

ALPHABET = ["wire", "send", "storm", "mend"]


def answer(seq):
    waiting = 0
    line_up = True
    for tok in seq:
        if tok == "wire":
            waiting += 1
        elif tok == "send":
            if line_up and waiting > 0:
                waiting -= 1
        elif tok == "storm":
            line_up = False
        elif tok == "mend":
            line_up = True
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(waiting)
