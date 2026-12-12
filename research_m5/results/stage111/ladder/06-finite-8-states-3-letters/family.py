"""A random automaton of 8 states over 3 letters (random_ladder.py, seed 11100, number 5)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[2, 5, 5], [0, 4, 5], [3, 5, 1], [7, 7, 3], [5, 3, 2], [5, 3, 2], [0, 6, 3], [6, 6, 1]]
ACCEPT = [True, False, True, False, True, False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
