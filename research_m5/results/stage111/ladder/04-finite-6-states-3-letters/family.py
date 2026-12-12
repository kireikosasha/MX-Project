"""A random automaton of 6 states over 3 letters (random_ladder.py, seed 11100, number 3)."""
ALPHABET = ['a', 'b', 'c']
DELTA = [[4, 3, 0], [4, 2, 4], [4, 3, 2], [3, 5, 0], [1, 1, 4], [1, 5, 4]]
ACCEPT = [False, False, True, False, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
