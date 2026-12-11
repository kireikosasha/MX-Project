"""A random automaton of 7 states over 2 letters (random_ladder.py, seed 4343, number 4)."""
ALPHABET = ['a', 'b']
DELTA = [[2, 3], [0, 5], [6, 0], [0, 2], [5, 6], [0, 0], [4, 1]]
ACCEPT = [False, False, True, False, False, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
