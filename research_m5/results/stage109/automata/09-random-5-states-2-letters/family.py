"""A random automaton of 5 states over 2 letters (random_dfa.py, seed 10900, number 8)."""
ALPHABET = ['a', 'b']
DELTA = [[0, 3], [4, 0], [1, 4], [4, 3], [2, 3]]
ACCEPT = [True, True, True, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
