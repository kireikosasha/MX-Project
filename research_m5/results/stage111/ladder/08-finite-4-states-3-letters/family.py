"""A random automaton of 4 states over 3 letters (random_ladder.py, seed 11100, number 7)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[2, 3, 0], [2, 2, 3], [2, 1, 2], [1, 0, 0]]
ACCEPT = [True, True, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
