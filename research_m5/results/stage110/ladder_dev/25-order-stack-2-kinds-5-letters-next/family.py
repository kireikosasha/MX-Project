"""Things of 2 kinds kept in the order they came, leaving from the end they came in at (a stack)
(random_ladder.py, seed 4343, number 4). ROLES[letter] is (in / out / skip, the kind)."""
ALPHABET = ['a', 'b', 'c', 'd', 'e']
ROLES = [('out', 1), ('out', 0), ('in', 1), ('in', 1), ('in', 0)]
def answer(seq):
    tape = []
    for t in seq:
        what, kind = ROLES[ALPHABET.index(t)]
        if what == 'in':
            tape.append(kind)
        elif what == 'out':
            if not tape or tape[-1] != kind:
                return 'no'
            tape.pop(-1)
    return 'ABC'[tape[-1]] if tape else 'none'
