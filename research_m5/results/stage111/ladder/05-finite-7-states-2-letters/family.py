"""A random automaton of 7 states over 2 letters (random_ladder.py, seed 11100, number 4)."""
ALPHABET = ['a', 'b']
DELTA = [[1, 5], [4, 3], [2, 6], [5, 1], [6, 1], [5, 6], [2, 4]]
ACCEPT = [False, False, True, True, False, False, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
