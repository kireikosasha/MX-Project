"""Border checkpoint lane.

A single lane leads to a border booth; it starts with nobody waiting and the
alarm off. Each token is one event at the booth. "car" means one more vehicle
joins the back of the waiting line. "alarm" switches the booth's alarm on (it
stays on if it already was), and "clear" switches it off (it stays off if it
already was). "wave" means the officer deals with the vehicle at the front of
the line: if nobody is waiting, nothing happens; otherwise that vehicle leaves
the line, and it counts as admitted if the alarm is off at that moment, or as
refused (turned back) if the alarm is on. Vehicles still waiting at the end
count as neither. The answer is "admitted" if more vehicles were admitted than
refused, "refused" if more were refused than admitted, and "even" if the two
counts are equal (including when no vehicle was dealt with at all).
"""

ALPHABET = ["car", "wave", "alarm", "clear"]


def answer(seq):
    waiting = 0
    alarm = False
    balance = 0  # admitted minus refused
    for tok in seq:
        if tok == "car":
            waiting += 1
        elif tok == "alarm":
            alarm = True
        elif tok == "clear":
            alarm = False
        elif tok == "wave":
            if waiting > 0:
                waiting -= 1
                balance += -1 if alarm else 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if balance > 0:
        return "admitted"
    if balance < 0:
        return "refused"
    return "even"
