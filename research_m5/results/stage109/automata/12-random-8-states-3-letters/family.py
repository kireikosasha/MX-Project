"""A random automaton of 8 states over 3 letters (random_dfa.py, seed 10900, number 11)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[5, 5, 4], [0, 3, 6], [7, 4, 3], [6, 4, 5], [1, 6, 3], [6, 3, 2], [7, 3, 4], [2, 4, 6]]
ACCEPT = [True, False, False, True, False, False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
