"""A random automaton of 8 states over 3 letters (random_ladder.py, seed 11000, number 5)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[3, 1, 0], [7, 2, 2], [6, 4, 2], [7, 0, 7], [5, 6, 4], [2, 2, 1], [2, 3, 7], [5, 6, 4]]
ACCEPT = [True, False, False, True, False, True, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
