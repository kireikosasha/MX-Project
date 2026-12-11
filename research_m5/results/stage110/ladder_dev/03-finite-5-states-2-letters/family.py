"""A random automaton of 5 states over 2 letters (random_ladder.py, seed 4343, number 2)."""
ALPHABET = ['a', 'b']
DELTA = [[2, 4], [3, 0], [0, 1], [4, 2], [4, 2]]
ACCEPT = [True, True, True, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
