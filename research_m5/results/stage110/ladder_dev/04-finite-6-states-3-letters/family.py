"""A random automaton of 6 states over 3 letters (random_ladder.py, seed 4343, number 3)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[5, 1, 3], [1, 5, 2], [1, 4, 4], [1, 0, 0], [4, 2, 1], [2, 0, 5]]
ACCEPT = [False, True, True, False, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
