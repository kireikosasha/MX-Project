"""A random automaton of 4 states over 3 letters (random_ladder.py, seed 4343, number 7)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[0, 1, 2], [2, 1, 2], [3, 1, 0], [3, 3, 1]]
ACCEPT = [True, False, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
