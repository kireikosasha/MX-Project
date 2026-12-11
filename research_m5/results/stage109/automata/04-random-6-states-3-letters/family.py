"""A random automaton of 6 states over 3 letters (random_dfa.py, seed 10900, number 3)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[0, 2, 1], [5, 2, 3], [0, 5, 3], [5, 5, 4], [5, 5, 1], [2, 5, 4]]
ACCEPT = [False, False, True, True, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
