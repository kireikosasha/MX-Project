"""A random automaton of 8 states over 3 letters (random_ladder.py, seed 4343, number 5)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[1, 7, 2], [6, 3, 3], [5, 4, 7], [0, 5, 6], [1, 1, 2], [7, 4, 0], [0, 2, 7], [4, 6, 2]]
ACCEPT = [True, False, True, False, True, True, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
