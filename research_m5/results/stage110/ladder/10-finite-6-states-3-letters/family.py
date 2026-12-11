"""A random automaton of 6 states over 3 letters (random_ladder.py, seed 11000, number 9)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[3, 2, 2], [5, 3, 1], [4, 1, 0], [4, 2, 3], [3, 2, 1], [5, 5, 0]]
ACCEPT = [True, True, False, False, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
