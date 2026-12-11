"""A random automaton of 4 states over 3 letters (random_ladder.py, seed 11000, number 1)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[2, 1, 2], [1, 3, 0], [3, 2, 2], [1, 3, 0]]
ACCEPT = [False, False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
