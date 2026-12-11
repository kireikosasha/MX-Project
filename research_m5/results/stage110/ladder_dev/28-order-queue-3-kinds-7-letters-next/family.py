"""Things of 3 kinds kept in the order they came, leaving from the end they came in at (no: from the other end, a queue)
(random_ladder.py, seed 4343, number 7). ROLES[letter] is (in / out / skip, the kind)."""
ALPHABET = ['a', 'b', 'c', 'd', 'e', 'f', 'g']
ROLES = [('in', 0), ('in', 1), ('in', 2), ('out', 2), ('out', 0), ('out', 2), ('out', 1)]
def answer(seq):
    tape = []
    for t in seq:
        what, kind = ROLES[ALPHABET.index(t)]
        if what == 'in':
            tape.append(kind)
        elif what == 'out':
            if not tape or tape[0] != kind:
                return 'no'
            tape.pop(0)
    return 'ABC'[tape[0]] if tape else 'none'
