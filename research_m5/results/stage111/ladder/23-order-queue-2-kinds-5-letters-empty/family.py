"""Things of 2 kinds kept in the order they came, leaving from the end they came in at (no: from the other end, a queue)
(random_ladder.py, seed 11100, number 2). ROLES[letter] is (in / out / skip, the kind)."""
ALPHABET = ['a', 'b', 'c', 'd', 'e']
ROLES = [('in', 1), ('skip', 0), ('out', 0), ('in', 0), ('out', 1)]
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
    return 'maybe' if tape else 'yes'
