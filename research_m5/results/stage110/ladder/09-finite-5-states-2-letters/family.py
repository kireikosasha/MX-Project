"""A random automaton of 5 states over 2 letters (random_ladder.py, seed 11000, number 8)."""
ALPHABET = ['a', 'b']
DELTA = [[3, 1], [4, 4], [1, 1], [4, 0], [2, 4]]
ACCEPT = [False, False, True, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
