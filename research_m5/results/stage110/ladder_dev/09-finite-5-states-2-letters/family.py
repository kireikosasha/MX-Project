"""A random automaton of 5 states over 2 letters (random_ladder.py, seed 4343, number 8)."""
ALPHABET = ['a', 'b']
DELTA = [[1, 4], [1, 3], [2, 0], [0, 3], [4, 2]]
ACCEPT = [True, True, False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
