"""Wedding hall seating.

A wedding hall has a bride's side and a groom's side, and the band starts the
evening silent. Each token is one event: "bride" means a guest of the bride's
family walks in, "groom" means a guest of the groom's family walks in, and
"band" means the band starts playing if it was silent, or stops if it was
playing. While the band is silent, an arriving guest sits down on their own
family's side. While the band is playing, an arriving guest goes straight onto
the dance floor instead. When the band stops, everyone on the dance floor sits
down together on the side of the family of the first guest who stepped onto
the floor during that set, and the floor is empty again (if nobody danced,
nothing happens). At the end of the sequence the evening is over: if the band
is still playing it stops, with the same effect. The answer is "bride" if more
guests are seated on the bride's side, "groom" if more are seated on the
groom's side, and "even" if both sides have the same number.
"""

ALPHABET = ["bride", "groom", "band"]


def answer(seq):
    bride_side = 0
    groom_side = 0
    playing = False
    floor = 0
    first_dancer = None

    def clear_floor():
        nonlocal bride_side, groom_side, floor, first_dancer
        if floor:
            if first_dancer == "bride":
                bride_side += floor
            else:
                groom_side += floor
        floor = 0
        first_dancer = None

    for tok in seq:
        if tok == "band":
            if playing:
                clear_floor()
            playing = not playing
        elif tok == "bride" or tok == "groom":
            if playing:
                if floor == 0:
                    first_dancer = tok
                floor += 1
            elif tok == "bride":
                bride_side += 1
            else:
                groom_side += 1
        else:
            raise ValueError("unknown token: %r" % (tok,))

    if playing:
        clear_floor()

    if bride_side > groom_side:
        return "bride"
    if groom_side > bride_side:
        return "groom"
    return "even"
