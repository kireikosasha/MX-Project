"""A stage magician's hat act.

The magician's top hat starts the show empty. "rabbit" or "dove" means the
assistant secretly slips that animal into the hat, on top of whatever is
already inside. "pull" means the magician reaches into the hat and pulls out
the animal lying on top (the most recently hidden one still inside) and shows
it to the audience; if the hat is empty the trick flops and nothing is shown.
"wand" means the magician waves the wand over the hat and every animal still
inside it vanishes for good, leaving the hat empty. The answer is the animal
the audience was shown more often over the whole show: "rabbit" or "dove",
or "tie" if both were shown equally often (including never).
"""

ALPHABET = ["rabbit", "dove", "pull", "wand"]


def answer(seq):
    hat = []      # animals inside the hat, last element on top
    lead = 0      # rabbits shown minus doves shown
    for tok in seq:
        if tok == "rabbit" or tok == "dove":
            hat.append(tok)
        elif tok == "pull":
            if hat:
                shown = hat.pop()
                lead += 1 if shown == "rabbit" else -1
        elif tok == "wand":
            hat.clear()
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if lead > 0:
        return "rabbit"
    if lead < 0:
        return "dove"
    return "tie"
