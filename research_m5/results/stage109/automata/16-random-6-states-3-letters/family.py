"""A random automaton of 6 states over 3 letters (random_dfa.py, seed 10900, number 15)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[3, 5, 1], [1, 2, 4], [2, 0, 5], [2, 2, 5], [2, 3, 4], [2, 5, 2]]
ACCEPT = [True, True, True, True, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
