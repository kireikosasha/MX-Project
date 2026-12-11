"""A random automaton of 6 states over 3 letters (random_dfa.py, seed 10900, number 9)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[4, 3, 4], [3, 1, 5], [3, 1, 0], [1, 1, 0], [3, 0, 2], [4, 2, 4]]
ACCEPT = [False, False, False, True, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
