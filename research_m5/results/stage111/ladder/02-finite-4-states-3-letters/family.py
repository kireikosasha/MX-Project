"""A random automaton of 4 states over 3 letters (random_ladder.py, seed 11100, number 1)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[1, 2, 0], [3, 1, 2], [0, 3, 2], [0, 0, 1]]
ACCEPT = [True, False, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
