"""Reindeer herd on the tundra.

A herder watches a herd that starts with 2 reindeer while the herding dog is
asleep, and reads the night's events one token at a time. "calf": a calf is
born and the herd grows by one. "dog": the dog wakes up and stands guard (if it
is already on guard nothing changes). "storm": the dog takes shelter and falls
asleep (nothing else changes). "wolf": if the dog is on guard it chases the
wolf away, no reindeer is lost, and the tired dog falls asleep; if the dog is
asleep the wolf takes one reindeer, unless the herd is already empty. The
answer is the number of reindeer left in the herd after the last token,
written as a decimal string such as "3".
"""

ALPHABET = ["calf", "wolf", "dog", "storm"]


def answer(seq):
    herd = 2
    guard = False
    for tok in seq:
        if tok == "calf":
            herd += 1
        elif tok == "dog":
            guard = True
        elif tok == "storm":
            guard = False
        elif tok == "wolf":
            if guard:
                guard = False
            elif herd > 0:
                herd -= 1
        else:
            raise ValueError("unknown token: %r" % (tok,))
    return str(herd)
