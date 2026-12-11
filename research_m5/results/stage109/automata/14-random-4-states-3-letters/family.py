"""A random automaton of 4 states over 3 letters (random_dfa.py, seed 10900, number 13)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[1, 1, 1], [3, 1, 2], [1, 3, 0], [0, 3, 2]]
ACCEPT = [False, True, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
