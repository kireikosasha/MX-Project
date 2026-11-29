"""Rice paddy keeper.

The paddy starts dry (water level 0), with no seedlings growing and an empty
barn; read the tokens in order. "rain" raises the water by one level, but the
bund holds at most 3: rain on a field already at 3 floods it, so the water stays
at 3 and one growing seedling (if any) drowns. "sun" lowers the water by one
level, but sun on a field already dry (level 0) makes one growing seedling (if
any) wither. "plant" adds one growing seedling if the field has water (level 1
or more) and does nothing on a dry field. "reap" works only on a dry field: it
moves every growing seedling into the barn as one sheaf each (the field is left
with none growing); on a wet field it does nothing. The answer is the number of
sheaves in the barn after the last token, written as a decimal number such as
"0" or "7"; seedlings still in the field do not count.
"""

ALPHABET = ["rain", "sun", "plant", "reap"]


def answer(seq):
    water = 0
    growing = 0
    barn = 0
    for tok in seq:
        if tok == "rain":
            if water < 3:
                water += 1
            elif growing > 0:
                growing -= 1
        elif tok == "sun":
            if water > 0:
                water -= 1
            elif growing > 0:
                growing -= 1
        elif tok == "plant":
            if water > 0:
                growing += 1
        elif tok == "reap":
            if water == 0:
                barn += growing
                growing = 0
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(barn)
