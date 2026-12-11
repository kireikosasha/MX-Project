"""5 kinds of brackets interleaved freely (a development task: the letters 2i and 2i+1 open and close kind i)."""
ALPHABET = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']
TABLE = [[((1, 0, 0, 0, 0), 0), ((-1, 0, 0, 0, 0), 0), ((0, 1, 0, 0, 0), 0), ((0, -1, 0, 0, 0), 0), ((0, 0, 1, 0, 0), 0), ((0, 0, -1, 0, 0), 0), ((0, 0, 0, 1, 0), 0), ((0, 0, 0, -1, 0), 0), ((0, 0, 0, 0, 1), 0), ((0, 0, 0, 0, -1), 0)]]
ACCEPT = [True]
def answer(seq):
    q, c = 0, [0] * 5
    for t in seq:
        step = TABLE[q][ALPHABET.index(t)]
        if step is None:
            return 'no'
        add, q = step
        c = [x + d for x, d in zip(c, add)]
        if min(c) < 0:
            return 'no'
    return 'yes' if not any(c) and ACCEPT[q] else 'maybe'
