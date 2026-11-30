"""A friendly two-player match at one table of a billiard hall.

Player A breaks, so A is at the table first and the score starts 0-0. Each
token is the result of one shot by whoever is currently at the table: "pot"
means the shooter sinks a ball, scores one point and stays at the table;
"miss" means the shooter scores nothing and the other player comes to the
table; "foul" means the shooter scores nothing, the opponent is awarded one
point, and the opponent comes to the table. After the last shot, the answer
is who is ahead on points: "A", "B", or "tie" when the scores are equal.
"""

ALPHABET = ["pot", "miss", "foul"]


def answer(seq):
    shooter = 0          # 0 = A at the table, 1 = B at the table
    lead = 0             # A's points minus B's points
    for tok in seq:
        if tok == "pot":
            lead += 1 if shooter == 0 else -1
        elif tok == "miss":
            shooter = 1 - shooter
        elif tok == "foul":
            shooter = 1 - shooter
            lead += 1 if shooter == 0 else -1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if lead > 0:
        return "A"
    if lead < 0:
        return "B"
    return "tie"
