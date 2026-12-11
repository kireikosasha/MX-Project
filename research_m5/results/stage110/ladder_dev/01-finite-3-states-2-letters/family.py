"""A random automaton of 3 states over 2 letters (random_ladder.py, seed 4343, number 0)."""
ALPHABET = ['a', 'b']
DELTA = [[1, 0], [2, 2], [2, 2]]
ACCEPT = [False, True, False]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
