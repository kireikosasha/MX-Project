"""A random automaton of 5 states over 2 letters (random_dfa.py, seed 10900, number 14)."""
ALPHABET = ['a', 'b']
DELTA = [[0, 1], [2, 4], [1, 3], [0, 4], [0, 4]]
ACCEPT = [True, True, True, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
