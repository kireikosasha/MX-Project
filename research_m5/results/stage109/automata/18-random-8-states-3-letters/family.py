"""A random automaton of 8 states over 3 letters (random_dfa.py, seed 10900, number 17)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[5, 5, 4], [2, 5, 1], [5, 6, 7], [4, 7, 3], [4, 1, 5], [3, 6, 0], [3, 5, 7], [1, 4, 0]]
ACCEPT = [False, False, False, True, True, False, True, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
