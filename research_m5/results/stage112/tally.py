"""Stage 112: the tables from the logs.

    python tally.py dev
    python tally.py test
"""
import glob
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ("dm-256", "dm-64", "dm-256-mem2.9m", "lstm-256", "lstm-512", "transformer-128x2", "transformer-256x4")
EQUAL = "dm-256-mem2.9m"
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


RIVALS = ("lstm-256", "lstm-512", "transformer-128x2", "transformer-256x4")


def verdicts(which):
    """The rules named in README before the test run, applied to the logs."""
    bits, weights, closing, swaps = read(which)
    extra, more = reference(which), enlarged(which)
    corpora = sorted({c for c, _ in bits if not c.startswith("no-")})
    out = []
    # 1. the cell against every rival on every corpus, and 10 % fewer bits on average
    full = [c for c in corpora if (c, CELL) in bits and all((c, m) in bits for m in RIVALS)]
    if full:
        best = {c: min(bits[(c, m)][1] for m in RIVALS) for c in full}
        wins = [c for c in full if bits[(c, CELL)][1] < best[c]]
        saving = sum(1 - bits[(c, CELL)][1] / best[c] for c in full) / len(full)
        word = ("succeeded" if len(wins) == len(full) and saving >= 0.10 else
                "partly" if len(wins) >= len(full) - 1 else "failed")
        out.append("1 main: the cell has fewer bits than every rival on %d of %d corpora, %.1f %% fewer than the "
                   "best rival on average -> %s" % (len(wins), len(full), 100 * saving, word))
    # 2. the small cell against the large transformer
    both = [c for c in corpora if (c, "dm-64") in bits and (c, "transformer-256x4") in bits]
    if both:
        n = sum(bits[(c, "dm-64")][1] < bits[(c, "transformer-256x4")][1] for c in both)
        out.append("2 small cell: dm-64 below transformer-256x4 on %d of %d corpora -> %s" % (
            n, len(both), "holds" if n >= len(both) - 1 else "does not hold"))
    # 7 (named here, out of order, as it was added last). Equal numbers: the cell with
    # its memory cut so that weights and counts together are no more than the weights
    # of the large transformer
    both = [c for c in corpora if (c, EQUAL) in bits and (c, "transformer-256x4") in bits]
    if both:
        n = sum(bits[(c, EQUAL)][1] < bits[(c, "transformer-256x4")][1] for c in both)
        out.append("7 equal numbers: %s below transformer-256x4 on %d of %d corpora -> %s" % (
            EQUAL, n, len(both), "holds" if n >= len(both) - 1 else "does not hold"))
    # 3. closing bytes farther than 256 bytes from the opener, on code
    for c in [c for c in corpora if c in ("py", "c", "py-dev")]:
        rate = {}
        for m in (CELL,) + RIVALS:
            far = [(n, r) for d, n, r, _ in closing.get((c, m), []) if int(d.split("..")[0]) > 256]
            if far and sum(n for n, _ in far):
                rate[m] = 100.0 * sum(r for _, r in far) / sum(n for n, _ in far)
        if CELL in rate and all(m in rate for m in RIVALS):
            rival = max(rate[m] for m in RIVALS)
            out.append("3 closing bytes (%s, farther than 256): the cell %.1f %%, the best rival %.1f %% -> %s" % (
                c, rate[CELL], rival, "holds" if rate[CELL] >= 99 and rival <= rate[CELL] - 10 else "does not hold"))
    # 4. the swapped encyclopedia against the memory alone
    pairs = [(t, r) for t, r, m in swaps if m == CELL and not t.startswith("no-")]
    if pairs:
        n = sum(swaps[(t, r, CELL)] < extra.get(r, {}).get("memory alone", 0) for t, r in pairs)
        need = int(round(0.75 * len(pairs)))
        out.append("4 swap: the cell with another corpus's weights beats the memory alone in %d of %d pairs -> %s" % (
            n, len(pairs), "holds" if n >= need else "does not hold"))
    # 5. the general reader against an LSTM taught on the corpus itself
    general = [c for c in corpora if ("no-" + c, c, CELL) in swaps and (c, "lstm-256") in bits]
    if general:
        n = sum(swaps[("no-" + c, c, CELL)] < bits[(c, "lstm-256")][1] for c in general)
        out.append("5 general reader: better than lstm-256 taught on the corpus on %d of %d corpora -> %s" % (
            n, len(general), "holds" if n >= len(general) - 1 else "does not hold"))
    # 6. the enlarged encyclopedia
    grown = [c for c in corpora if c in more and more[c][0] >= 1_000_000 and (c, CELL) in bits]
    if grown:
        n = sum(more[c][1] < bits[(c, CELL)][1] for c in grown)
        out.append("6 enlarged: fewer bits with the same weights on %d of %d corpora -> %s" % (
            n, len(grown), "holds" if n == len(grown) else "does not hold"))
    return out


if __name__ == "__main__":
    main()
    found = verdicts(sys.argv[1])
    if found:
        print()
        print("The rules named before the test run (README, stage 112)")
        for line in found:
            print(line)
