"""A random automaton of 3 states over 2 letters (random_dfa.py, seed 10900, number 18)."""
ALPHABET = ['a', 'b']
DELTA = [[1, 1], [2, 2], [1, 0]]
ACCEPT = [False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
