"""Photo studio lobby.

A studio opens with an empty waiting line and a camera holding a fresh roll of
4 frames. Read the tokens in order: "client" means a new customer walks in and
joins the back of the waiting line; "click" means the photographer presses the
shutter -- if the roll still has at least one frame, one frame is used up and,
if anyone is waiting, the customer at the front of the line is photographed and
leaves (with nobody waiting the frame is simply wasted on a test shot); if the
roll is empty the click does nothing at all; "film" means the photographer
loads a fresh roll, so the camera again holds exactly 4 frames (any frames left
on the old roll are lost, they do not add up). The answer is the number of
customers still waiting in the line when the sequence ends, written as a
decimal string such as "0" or "3".
"""

ALPHABET = ["client", "click", "film"]

ROLL_SIZE = 4


def answer(seq):
    waiting = 0
    frames = ROLL_SIZE
    for tok in seq:
        if tok == "client":
            waiting += 1
        elif tok == "click":
            if frames > 0:
                frames -= 1
                if waiting > 0:
                    waiting -= 1
        elif tok == "film":
            frames = ROLL_SIZE
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(waiting)
