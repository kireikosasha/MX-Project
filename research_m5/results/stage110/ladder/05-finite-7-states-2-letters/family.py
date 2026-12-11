"""A random automaton of 7 states over 2 letters (random_ladder.py, seed 11000, number 4)."""
ALPHABET = ['a', 'b']
DELTA = [[6, 6], [4, 3], [5, 1], [5, 3], [5, 2], [2, 1], [2, 3]]
ACCEPT = [False, True, True, False, True, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
