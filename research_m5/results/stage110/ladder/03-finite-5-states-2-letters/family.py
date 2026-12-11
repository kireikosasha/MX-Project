"""A random automaton of 5 states over 2 letters (random_ladder.py, seed 11000, number 2)."""
ALPHABET = ['a', 'b']
DELTA = [[2, 1], [1, 0], [2, 3], [3, 4], [0, 2]]
ACCEPT = [False, True, True, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
