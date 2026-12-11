"""A random automaton of 6 states over 3 letters (random_ladder.py, seed 4343, number 9)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[1, 3, 4], [0, 1, 0], [3, 5, 5], [3, 1, 2], [3, 1, 3], [0, 0, 2]]
ACCEPT = [True, True, True, True, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
