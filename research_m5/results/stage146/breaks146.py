"""Stage 146, a look after the run: where the writing of an answer breaks.  For every answer of a half of the real
questions the first byte that got a half or less is found, and the bits of the answer are split by the place of the
byte: the first byte of the answer (the pointer has to choose the word), the rest of the first word, the first bytes
of the later words (the pointer has to go on), the bytes inside them, the bytes between words.

    python breaks146.py [--part dev] NAME=FILE.npy [NAME=FILE.npy ...]
"""
import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCHOOL = os.path.join(HERE, "..", "stage145", "data")
MB = 10 ** 6
PLACES = ("the first byte of the answer", "the rest of the first word", "the first byte of a later word",
          "inside a later word", "between words")


def places_of(b):
    """The place of every byte of an answer."""
    word_byte = [chr(c).isalnum() or c >= 128 for c in b]
    out, word = [], 0
    for i in range(len(b)):
        if i == 0:
            out.append(0)
        elif not word_byte[i]:
            out.append(4)
        elif not word_byte[i - 1]:
            word += 1
            out.append(2)
        else:
            out.append(1 if word == 0 else 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="dev", choices=("dev", "test"))
    ap.add_argument("readers", nargs="+", help="NAME=FILE.npy: the log-probability of every byte of squad-valid")
    args = ap.parse_args()
    text = np.memmap(os.path.join(SCHOOL, "school8"), dtype=np.uint8, mode="r")[90 * MB:91 * MB]
    with open(os.path.join(SCHOOL, "school-probes.jsonl")) as fh:
        probes = [p for p in map(json.loads, fh) if p["split"] == "valid" and p["part"] == args.part]
    half = np.log(0.5)
    for reader in args.readers:
        name, path = reader.split("=", 1)
        ll = np.load(path).astype(np.float64)
        first = {}
        bits = np.zeros(len(PLACES))
        for p in probes:
            a, n = p["at"], p["length"]
            b = bytes(text[a:a + n])
            assert b.decode("utf-8", "replace") == p["obj"]
            where = places_of(b)
            for i in range(n):
                bits[where[i]] -= ll[a + i] / np.log(2)
            bad = np.nonzero(ll[a:a + n] <= half)[0]
            words = len(p["obj"].split())
            group = "one word" if words == 1 else "two or three words" if words <= 3 else "four words and more"
            key = "written" if len(bad) == 0 else PLACES[where[bad[0]]]
            for g in ("all", group):
                first.setdefault(g, {}).setdefault(key, 0)
                first[g][key] += 1
        print("%s, the %s half, %d answers: where the first byte with a half or less stands" % (name, args.part, len(probes)))
        for g in ("all", "one word", "two or three words", "four words and more"):
            n = sum(first[g].values())
            print("  %-20s (%4d): %s" % (g, n, "; ".join("%s %.1f %%" % (k, 100 * first[g].get(k, 0) / n)
                                                          for k in ("written",) + PLACES)))
        print("  the bits of an answer (%.2f): %s" % (bits.sum() / len(probes), "; ".join(
            "%s %.2f (%.0f %%)" % (k, v / len(probes), 100 * v / bits.sum()) for k, v in zip(PLACES, bits))))


if __name__ == "__main__":
    main()
