"""Stage 112: the tables from the logs.

    python tally.py dev
    python tally.py test
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ("dm-256", "dm-64", "lstm-256", "lstm-512", "transformer-128x2", "transformer-256x4")
CELL = "dm-256"


def reference(which):
    """Numbers that are not models with weights: the memory of the corpus
    alone (from the logs of the cell) and ordinary compressors (classic.txt)."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(HERE, "logs", which, "*__%s.log" % CELL))):
        for line in open(path, errors="replace"):
            if line.startswith("MEMORY"):
                rows.setdefault(line.split()[1], {})["memory alone"] = float(line.split(":")[1].split()[0])
            elif line.startswith("the memory of the corpus holds"):
                rows.setdefault(os.path.basename(path).split("__")[0], {})["counts in the memory"] = int(line.split()[6])
    path = os.path.join(HERE, "logs", which, "classic.txt")
    for line in open(path) if os.path.exists(path) else []:
        part = line.split()
        if part and part[0] == "CLASSIC":
            rows.setdefault(part[1], {}).update(
                {"xz": float(part[3]), "xz after the training text": float(part[5]), "bz2": float(part[7])})
    return rows


def enlarged(which):
    """{corpus: (bytes added to the memory, bits per byte with them)} from the logs more__*."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(HERE, "logs", which, "more__*.log"))):
        corpus = os.path.basename(path).split("__")[1]
        added = None
        for line in open(path, errors="replace"):
            if line.startswith("the memory is enlarged by"):
                added = int(line.split()[5])
            elif line.startswith("RESULT") and added:
                rows[corpus] = (added, float(line.split()[8]))
    return rows


def read(which):
    bits, weights, closing, swaps = {}, {}, {}, {}
    for path in sorted(glob.glob(os.path.join(HERE, "logs", which, "*.log"))):
        name = os.path.basename(path)[:-4]
        if name.startswith("more__"):
            continue
        for line in open(path, errors="replace"):
            part = line.split()
            if line.startswith("RESULT"):
                if name.startswith("swap__"):
                    _, taught, _, reads, label = name.split("__")
                    swaps[(taught, reads, label)] = float(part[8])
                elif name.startswith("general__"):
                    _, reads, label = name.split("__")
                    swaps[("no-" + reads, reads, label)] = float(part[8])
                else:
                    bits[(part[1], part[2])] = (float(part[6]), float(part[8]))
                    weights[part[2]] = int(part[4])
            elif line.startswith("CLOSING"):
                closing.setdefault((part[1], part[2]), []).append(
                    (part[4], int(part[6]), int(part[8]), int(part[10])))
    return bits, weights, closing, swaps


def main():
    which = sys.argv[1]
    bits, weights, closing, swaps = read(which)
    corpora = sorted({c for c, _ in bits if not c.startswith("no-")})
    labels = [m for m in ORDER if any((c, m) in bits for c in corpora)]
    labels += sorted({m for _, m in bits} - set(labels))
    print("Bits per byte on the test text (valid in brackets)")
    print("%-8s" % "corpus" + "".join("%22s" % m for m in labels))
    print("%-8s" % "weights" + "".join("%22d" % weights[m] for m in labels))
    for c in corpora:
        print("%-8s" % c + "".join(
            "%14.4f (%5.3f)" % (bits[(c, m)][1], bits[(c, m)][0]) if (c, m) in bits else "%22s" % "-"
            for m in labels))
    full = [c for c in corpora if all((c, m) in bits for m in labels)]
    if full:
        print("%-8s" % "mean" + "".join("%14.4f        " % (sum(bits[(c, m)][1] for c in full) / len(full))
                                        for m in labels))
        print()
        print("The cell against the best rival")
        for c in full if CELL in labels else ():
            rival = min((m for m in labels if not m.startswith("dm")), key=lambda m: bits[(c, m)][1])
            cell, best = bits[(c, CELL)][1], bits[(c, rival)][1]
            print("%-8s cell %.4f  best rival %-18s %.4f  the cell needs %.1f %% fewer bits" % (
                c, cell, rival, best, 100 * (1 - cell / best)))
    extra = reference(which)
    if extra:
        print()
        print("For reference, bits per byte on the test text with no weights at all")
        columns = ("memory alone", "xz", "xz after the training text", "bz2", "counts in the memory")
        print("%-8s" % "corpus" + "".join("%28s" % c for c in columns))
        for c in corpora:
            print("%-8s" % c + "".join(
                "%28s" % (("%d" if k.startswith("counts") else "%.4f") % extra[c][k] if k in extra.get(c, {}) else "-")
                for k in columns))
    if closing:
        print()
        print("Which closing byte: right answers, %, by the distance to the opener (count in brackets)")
        for c in corpora:
            rows = [m for m in labels if (c, m) in closing]
            if not rows:
                continue
            first = closing[(c, rows[0])]
            print("%-8s %-18s" % (c, "") + "".join("%16s" % ("%s (%d)" % (d, n)) for d, n, _, _ in first))
            print("%-8s %-18s" % ("", "the top of the stack") + "".join(
                "%16s" % ("%.1f" % (100 * s / n) if n else "-") for _, n, _, s in first))
            for m in rows:
                print("%-8s %-18s" % ("", m) + "".join(
                    "%16s" % ("%.1f" % (100 * r / n) if n else "-") for _, n, r, _ in closing[(c, m)]))
    if swaps:
        print()
        print("The encyclopedia swapped: weights taught on one corpus read another (bits per byte);")
        print("taught on no-X: the general reader, taught on the other corpora of the set")
        print("%-10s %-8s %12s %12s %14s %12s %12s" % (
            "taught", "reads", "lstm alone", "dm + memory", "memory alone", "lstm at home", "dm at home"))
        for taught, reads in sorted({(t, r) for t, r, _ in swaps}, key=lambda p: (p[0].startswith("no-"), p)):
            def cell(key, table=swaps):
                return "%12.4f" % table[key] if key in table else "%12s" % "-"
            home = lambda m: "%12.4f" % bits[(reads, m)][1] if (reads, m) in bits else "%12s" % "-"
            alone = extra.get(reads, {}).get("memory alone")
            print("%-10s %-8s" % (taught, reads) + cell((taught, reads, "lstm-256")) + cell((taught, reads, "dm-256"))
                  + ("%14.4f" % alone if alone else "%14s" % "-") + home("lstm-256") + home("dm-256"))


    more = enlarged(which)
    if more:
        print()
        print("The encyclopedia enlarged, the weights untouched (%s, bits per byte)" % CELL)
        print("%-8s %12s %12s %12s %10s" % ("corpus", "MB added", "before", "after", "fewer, %"))
        for c in corpora:
            if c in more and (c, CELL) in bits:
                before, (added, after) = bits[(c, CELL)][1], more[c]
                print("%-8s %12.1f %12.4f %12.4f %10.1f" % (c, added / 1e6, before, after, 100 * (1 - after / before)))


if __name__ == "__main__":
    main()
