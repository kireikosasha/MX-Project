"""Stage 173: the rules of README, named before any number of this stage.

Stage 140: the cell taught on English and Russian (M) reads Greek untaught 2.61 % better than the better cell of one
language (rule A), and taught on Greek (M+) it ends 2.18 % below the cell taught on Greek from scratch (N, rule C).
But M made twice the steps of the cells of one language, and M+ three times the steps of N.  Two cells part the
languages from the steps:

  E33  the English cell of stage 124: 33 epochs (the 88 MB of enwik8 three times); it reads Greek as it is;
  N33  Greek from scratch for 33 epochs (the 88 MB of elwik8 three times), the same program as N.

  A2. The Greek valid untaught, E33 against E (11 epochs of English), in per cent of the bits.  Within 0.97 % either
      way (the spread of seeds): more steps on one language do not make the reader more general.  Higher by 0.97 %
      or more: they make it narrower.  Lower by 0.97 % or more but by less than the gain of A (M against the better
      of E and R): the steps give a part of the gain of A.  Lower by the gain of A or more: the gain of A can be all
      from the number of steps.
  C2. The kept cells on the Greek valid, M+ against N33.  Within 0.97 % either way: foreign text stands in for own
      text (with the same number of steps the reader of two languages is not better at the end).  M+ lower by 0.97 %
      or more: the two languages give the third what its own text does not.  M+ higher by 0.97 % or more: own text
      is worth more than foreign text.
  E2. A caveat if on the Greek test the answer of A2 or of C2 is another.
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
E, E1 = "enwik8__dev-dm-256-e11-foreign.keep", "enwik8__dev-dm-256-e11-foreign-seed1.keep"
R, M = "ruwik8__dev-dm-256-e11-foreign.keep", "mix__dev-dm-256-e22-foreign.keep"
E33 = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep"
N, MP, N33 = "elwik8__native-dm-256-e11", "elwik8__from-mix-dm-256-e11", "elwik8__native-dm-256-e33"
SEEDS = 0.97


def read(path):
    out = {}
    for line in open(path):
        m = re.search(r"READ136 (\S+) \((\d+) weights\) .* reads \S+ \S+: ([0-9.]+), without the long copies "
                      r"\(([0-9.]+) % of the places\) ([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3)), float(m.group(5)), int(m.group(2))
    return out


def run(path):
    """{epoch: bits} of the Greek valid of a run of more140.py and the number of its RESULT line (None if none)."""
    epochs, result = {}, None
    for line in open(path):
        m = re.search(r"^epoch (\d+)  valid of elwik8 ([0-9.]+)", line)
        if m:
            epochs[int(m.group(1))] = float(m.group(2))
        m = re.search(r"^RESULT more140 .* valid of elwik8 ([0-9.]+)", line)
        if m:
            result = float(m.group(1))
    return epochs, result


def per(a, b):
    return 100.0 * (a / b - 1)


def rule_a2(e33, e, gain):
    d = per(e33, e)
    return d, ("the gain of A can be all from the number of steps" if d <= gain else
               "the steps give a part of the gain of A" if d <= -SEEDS else
               "more steps on one language do not make the reader more general" if d < SEEDS else
               "more steps on one language make the reader narrower")


def rule_c2(mp, n33):
    c = per(mp, n33)
    return c, ("the two languages give the third what its own text does not" if c <= -SEEDS else
               "foreign text stands in for own text" if c < SEEDS else
               "own text is worth more than foreign text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    ap.add_argument("--logs140", default=os.path.join(HERE, "..", "stage140", "logs"))
    args = ap.parse_args()
    old = lambda name: os.path.join(args.logs140, name)  # noqa: E731
    new = lambda name: os.path.join(args.logs, name)  # noqa: E731
    zero, zero_test = read(old("read140-el-valid.log")), read(old("read140-el-test.log"))
    final, final_test = read(old("read140-el-final-valid.log")), read(old("read140-el-final-test.log"))
    more, more_test = read(new("read173-el-valid.log")), read(new("read173-el-test.log"))
    last, last_test = read(new("read173-el-final-valid.log")), read(new("read173-el-final-test.log"))
    n_run, _ = run(old(N + ".log"))
    n33_run, n33_result = run(new(N33 + ".log"))
    # the checks of the programs
    assert sorted(n33_run) == list(range(1, 34)), "N33 has not its 33 epochs"
    assert n33_result is not None and abs(last[N33 + ".keep"][0] - n33_result) < 2e-4, "N33 is not read as it left its run"
    assert abs(n33_result - min(n33_run.values())) < 2e-4, "the kept N33 is not its best epoch"
    sizes = {v[2] for v in list(zero.values()) + list(final.values()) + list(more.values()) + list(last.values())}
    assert len(sizes) == 1, "the cells are not of one size"
    e, e1, r, m = zero[E][0], zero[E1][0], zero[R][0], zero[M][0]
    n, mp, e33, n33 = final[N + ".keep"][0], final[MP + ".keep"][0], more[E33][0], last[N33 + ".keep"][0]
    gain = per(m, min(e, r))
    print("dm-256, %d weights; the Greek valid (elwik8), every cell with the Greek memory and the Greek library:" % sizes.pop())
    print("  without teaching: E (11 epochs of English) %.4f (the second seed %.4f), E33 (33 epochs of English) %.4f; "
          "R %.4f, M %.4f" % (e, e1, e33, r, m))
    a, word_a = rule_a2(e33, e, gain)
    print("  A2: %s (E33 is %+.2f %% from E and %+.2f %% from its second seed; the gain of A is %+.2f %%; M is %+.2f %% "
          "from E33)" % (word_a, a, per(e33, e1), gain, per(m, e33)))
    print("  taught on Greek: N (11 epochs) %.4f, N33 (33 epochs) %.4f (%+.2f %% from N), M+ (22 epochs of two "
          "languages, then 11 of Greek) %.4f" % (n, n33, per(n33, n), mp))
    c, word_c = rule_c2(mp, n33)
    print("  C2: %s (M+ is %+.2f %% from N33; from N it is %+.2f %%)" % (word_c, c, per(mp, n)))
    print("  the Greek valid of N33 by epoch (a pass is 11 epochs):")
    for p in range(3):
        print("     pass %d  " % (p + 1) + " ".join("%.4f" % n33_run[k] for k in range(11 * p + 1, 11 * p + 12)))
    print("     N       " + " ".join("%.4f" % n_run[k] for k in range(1, 12)))
    reach = [k for k in range(1, 34) if n33_run[k] <= mp]
    print("     N33 gets to the kept M+ (%.4f) %s" % (mp, ("after epoch %d" % reach[0]) if reach else "in none of its epochs"))
    et, e33t, rt, mt = zero_test[E][0], more_test[E33][0], zero_test[R][0], zero_test[M][0]
    mpt, n33t, nt = final_test[MP + ".keep"][0], last_test[N33 + ".keep"][0], final_test[N + ".keep"][0]
    at, word_at = rule_a2(e33t, et, per(mt, min(et, rt)))
    ct, word_ct = rule_c2(mpt, n33t)
    print("  E2: the Greek test: without teaching E %.4f, E33 %.4f (%+.2f %%); the kept N %.4f, N33 %.4f, M+ %.4f (M+ is "
          "%+.2f %% from N33)%s%s" % (
              et, e33t, at, nt, n33t, mpt, ct,
              "" if word_at == word_a else " -- a caveat: on the test the answer of A2 is: " + word_at,
              "" if word_ct == word_c else " -- a caveat: on the test the answer of C2 is: " + word_ct))


if __name__ == "__main__":
    main()
