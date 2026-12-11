"""A random automaton of 6 states over 3 letters (random_ladder.py, seed 11000, number 3)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[5, 3, 2], [2, 1, 4], [5, 2, 5], [0, 5, 5], [2, 0, 1], [1, 4, 1]]
ACCEPT = [True, True, False, True, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
