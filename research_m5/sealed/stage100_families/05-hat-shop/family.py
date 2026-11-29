"""Hat shop shelf. The shop opens with an empty shelf and sunny weather. The
token 'felt' delivers one felt hat to the shelf and 'straw' delivers one straw
hat. The tokens 'rain' and 'sun' set the weather, which stays that way until the
next weather token. The token 'buyer' is a customer who takes one hat off the
shelf: in rainy weather a felt hat if the shelf has one, otherwise a straw hat;
in sunny weather a straw hat if the shelf has one, otherwise a felt hat; if the
shelf is empty the customer leaves with nothing and nothing changes. The answer
describes the shelf at closing time: 'empty' if no hats are left, otherwise
'felt' or 'straw' for whichever kind has more hats on the shelf, or 'tie' if
both kinds have the same number of hats.
"""

ALPHABET = ["felt", "straw", "buyer", "rain", "sun"]


def answer(seq):
    felt = 0
    straw = 0
    rainy = False
    for tok in seq:
        if tok == "felt":
            felt += 1
        elif tok == "straw":
            straw += 1
        elif tok == "rain":
            rainy = True
        elif tok == "sun":
            rainy = False
        elif tok == "buyer":
            if rainy:
                if felt > 0:
                    felt -= 1
                elif straw > 0:
                    straw -= 1
            else:
                if straw > 0:
                    straw -= 1
                elif felt > 0:
                    felt -= 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if felt == 0 and straw == 0:
        return "empty"
    if felt > straw:
        return "felt"
    if straw > felt:
        return "straw"
    return "tie"
