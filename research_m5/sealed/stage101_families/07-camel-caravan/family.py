"""A camel caravan crosses the desert.

The caravan sets out with 1 camel and no water. The tokens are read in order:
"camel" means one more camel joins the caravan; "well" means the caravan reaches
a well and refills its water to exactly 2 skins per camel it has at that moment
(water becomes 2 x camels, whatever was left before); "dune" means one day of
crossing sand: if there is any water, one skin is drunk (water goes down by 1),
otherwise one camel dies of thirst (camels go down by 1, never below 0; water
stays 0). Camels lost later do not take their water with them. The answer is the
number of camels in the caravan after the last token, written as a decimal
number (for example "3").
"""

ALPHABET = ["camel", "well", "dune"]


def answer(seq):
    camels = 1
    water = 0
    for tok in seq:
        if tok == "camel":
            camels += 1
        elif tok == "well":
            water = 2 * camels
        elif tok == "dune":
            if water > 0:
                water -= 1
            elif camels > 0:
                camels -= 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(camels)
