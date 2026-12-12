"""A random automaton of 5 states over 2 letters (random_ladder.py, seed 11100, number 2)."""
ALPHABET = ['a', 'b']
DELTA = [[4, 3], [2, 2], [3, 3], [1, 1], [4, 2]]
ACCEPT = [False, False, True, False, True]
def answer(seq):
    q = 0
    for t in seq:
        q = DELTA[q][ALPHABET.index(t)]
    return 'yes' if ACCEPT[q] else 'no'
