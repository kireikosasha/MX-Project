"""A random automaton of 4 states over 3 letters (random_ladder.py, seed 11000, number 7)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[0, 3, 3], [1, 2, 1], [2, 1, 2], [3, 0, 2]]
ACCEPT = [True, True, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
