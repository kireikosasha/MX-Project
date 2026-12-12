"""A random automaton of 6 states over 3 letters (random_ladder.py, seed 11100, number 9)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[0, 5, 5], [2, 3, 2], [0, 3, 5], [4, 5, 1], [1, 4, 4], [1, 2, 2]]
ACCEPT = [False, True, True, False, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
