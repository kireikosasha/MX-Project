"""Things of 3 kinds kept in the order they came, leaving from the end they came in at (a stack)
(random_ladder.py, seed 11000, number 5). ROLES[letter] is (in / out / skip, the kind)."""
ALPHABET = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
ROLES = [('in', 0), ('out', 1), ('out', 2), ('in', 1), ('in', 2), ('out', 0), ('out', 2)]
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
