"""A random automaton of 3 states over 2 letters (random_ladder.py, seed 4343, number 6)."""
ALPHABET = ['a', 'b']
DELTA = [[2, 1], [2, 1], [0, 0]]
ACCEPT = [True, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
