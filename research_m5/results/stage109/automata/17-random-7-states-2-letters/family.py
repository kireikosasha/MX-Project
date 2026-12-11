"""A random automaton of 7 states over 2 letters (random_dfa.py, seed 10900, number 16)."""
ALPHABET = ['a', 'b']
DELTA = [[3, 5], [4, 5], [5, 1], [6, 3], [2, 2], [3, 2], [1, 4]]
ACCEPT = [True, True, False, False, False, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
