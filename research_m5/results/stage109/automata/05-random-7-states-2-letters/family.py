"""A random automaton of 7 states over 2 letters (random_dfa.py, seed 10900, number 4)."""
ALPHABET = ['a', 'b']
DELTA = [[5, 3], [2, 4], [6, 2], [0, 0], [1, 2], [1, 3], [4, 3]]
ACCEPT = [True, True, False, False, True, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
