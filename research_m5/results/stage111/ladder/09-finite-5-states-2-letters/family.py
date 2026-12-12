"""A random automaton of 5 states over 2 letters (random_ladder.py, seed 11100, number 8)."""
ALPHABET = ['a', 'b']
DELTA = [[0, 3], [2, 1], [3, 0], [1, 4], [0, 0]]
ACCEPT = [False, False, False, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
