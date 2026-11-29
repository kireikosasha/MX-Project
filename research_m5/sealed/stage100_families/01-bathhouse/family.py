"""Steam room of a small bathhouse.

The room starts empty and cold, and two things are tracked while the tokens are
read in order: how many bathers are inside and how much steam is in the room
(both start at 0 and neither has an upper limit). "in" means one bather walks in
(bathers + 1). "out" means one bather walks out (bathers - 1), but if the room
is already empty nothing happens. "ladle" means the attendant pours a ladle of
water on the hot stones (steam + 1). "door" means the door is propped open for a
moment and half the steam escapes: the steam becomes half of what it was,
rounded down (so 5 becomes 2, 1 becomes 0, 0 stays 0); the door does not change
the number of bathers. After the last token the answer is "empty" if no bather
is inside; otherwise it compares the steam with the number of bathers: "steamy"
if the steam is greater, "even" if they are equal, and "chilly" if the steam is
smaller.
"""

ALPHABET = ["in", "out", "ladle", "door"]


def answer(seq):
    bathers = 0
    steam = 0
    for tok in seq:
        if tok == "in":
            bathers += 1
        elif tok == "out":
            if bathers > 0:
                bathers -= 1
        elif tok == "ladle":
            steam += 1
        elif tok == "door":
            steam //= 2
        else:
            raise ValueError("unknown token: %r" % (tok,))
    if bathers == 0:
        return "empty"
    if steam > bathers:
        return "steamy"
    if steam == bathers:
        return "even"
    return "chilly"
