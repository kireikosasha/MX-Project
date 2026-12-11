"""A random automaton of 5 states over 2 letters (random_dfa.py, seed 10900, number 2)."""
ALPHABET = ['a', 'b']
DELTA = [[3, 3], [3, 0], [4, 4], [1, 2], [2, 3]]
ACCEPT = [False, True, True, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
