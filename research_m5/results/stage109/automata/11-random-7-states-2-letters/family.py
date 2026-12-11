"""A random automaton of 7 states over 2 letters (random_dfa.py, seed 10900, number 10)."""
ALPHABET = ['a', 'b']
DELTA = [[1, 3], [4, 5], [1, 6], [4, 6], [0, 2], [5, 6], [0, 4]]
ACCEPT = [True, False, True, False, False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
