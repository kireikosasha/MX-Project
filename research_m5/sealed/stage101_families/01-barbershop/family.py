"""A one-barber shop opens with nobody waiting and the barber awake, and each
token is one event of the day: "walkin" means a new customer arrives and sits
down on the waiting bench (the bench has no limit); "nap" means the barber
dozes off in his chair; "coffee" means the barber drinks a coffee and is awake
again (nap while already napping, or coffee while already awake, changes
nothing); "snip" means the barber tries to finish a haircut, which only
happens if he is awake and at least one customer is waiting -- then one
customer leaves the bench with a fresh haircut; otherwise the snip does
nothing. The answer is the number of haircuts given during the whole day,
written as a decimal number (for example "0", "3", "12").
"""

ALPHABET = ["walkin", "snip", "nap", "coffee"]


def answer(seq):
    waiting = 0
    awake = True
    served = 0
    for tok in seq:
        if tok == "walkin":
            waiting += 1
        elif tok == "nap":
            awake = False
        elif tok == "coffee":
            awake = True
        elif tok == "snip":
            if awake and waiting > 0:
                waiting -= 1
                served += 1
    return str(served)
