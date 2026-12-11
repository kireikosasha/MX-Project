"""A random automaton of 8 states over 3 letters (random_dfa.py, seed 10900, number 5)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[1, 0, 6], [3, 4, 7], [4, 5, 4], [3, 0, 0], [0, 1, 5], [1, 2, 6], [7, 3, 1], [2, 2, 7]]
ACCEPT = [False, True, True, False, False, True, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
