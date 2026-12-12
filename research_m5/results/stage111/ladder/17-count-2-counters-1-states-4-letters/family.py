"""A random machine of 2 counters and 1 control states over 4 letters (random_ladder.py, seed 11100,
number 6). TABLE[state][letter] is (what is added to every counter, the next state), or None: forbidden."""
ALPHABET = ['a', 'b', 'c', 'd']
TABLE = [[((0, 1), 0), ((1, -1), 0), ((0, 0), 0), ((-1, 0), 0)]]
ACCEPT = [True]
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
