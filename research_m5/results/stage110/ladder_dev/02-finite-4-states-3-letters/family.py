"""A random automaton of 4 states over 3 letters (random_ladder.py, seed 4343, number 1)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[3, 0, 1], [2, 1, 2], [3, 1, 2], [0, 0, 0]]
ACCEPT = [True, True, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
