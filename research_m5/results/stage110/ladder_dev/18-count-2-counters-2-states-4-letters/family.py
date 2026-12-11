"""A random machine of 2 counters and 2 control states over 4 letters (random_ladder.py, seed 4343,
number 7). TABLE[state][letter] is (what is added to every counter, the next state), or None: forbidden."""
ALPHABET = ['a', 'b', 'c', 'd']
TABLE = [[((-1, 0), 1), ((1, 1), 0), ((1, 1), 0), ((0, 0), 0)], [((1, -1), 1), ((0, 0), 1), ((1, -1), 0), ((0, 1), 1)]]
ACCEPT = [True, False]
def answer(seq):
    q, c = 0, [0] * 2
    for t in seq:
        step = TABLE[q][ALPHABET.index(t)]
        if step is None:
            return 'no'
        add, q = step
        c = [x + d for x, d in zip(c, add)]
        if min(c) < 0:
            return 'no'
    return 'yes' if not any(c) and ACCEPT[q] else 'maybe'
