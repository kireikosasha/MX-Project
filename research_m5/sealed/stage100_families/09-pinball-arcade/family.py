"""Pinball score with a multiplier and locked balls.

Read the tokens as events in one game of pinball. Keep three things in mind:
the score (starts at 0), the multiplier (starts at 1, never goes above 3) and
the number of locked balls (starts at 0, no limit). "bumper" adds the current
multiplier to the score. "ramp" raises the multiplier by 1, but not past 3.
"lock" locks one more ball. "drain" means a ball fell down the outlane: if at
least one ball is locked, one locked ball is released to keep play going (the
locked count drops by 1 and the multiplier is kept); if no ball is locked, the
multiplier falls back to 1. The answer is the final score, written as a decimal
number (for example "7").
"""

ALPHABET = ["bumper", "ramp", "lock", "drain"]


def answer(seq):
    score = 0
    mult = 1
    locked = 0
    for tok in seq:
        if tok == "bumper":
            score += mult
        elif tok == "ramp":
            if mult < 3:
                mult += 1
        elif tok == "lock":
            locked += 1
        elif tok == "drain":
            if locked > 0:
                locked -= 1
            else:
                mult = 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(score)
