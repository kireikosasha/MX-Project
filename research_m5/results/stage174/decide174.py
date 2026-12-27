"""Stage 174: the rules of README, named before any number on the Hebrew text.

dm-256 readers (1.36 M weights) read the Hebrew valid (hewik8) as they are, each with the Hebrew memory and the Hebrew
library: the cells of one language (E English, R Russian, N Greek), of two (M: English and Russian mixed), of three
in turn (M+: M, then Greek alone).  H is taught on hewik8 from scratch (11 epochs); the cells that start with the
weights of M and of M+ are taught for the first 3 epochs of the same schedule.

  A3. Untaught, M against the best cell of one language (E, R, N), in per cent of the bits.  Lower by 1.94 % or more
      (two spreads of seeds): the answer A of stage 140 repeats on a fourth language.  Within 1.94 % either way: it
      does not repeat.  Higher: worse.
  K.  Untaught, M+ against M.  Lower by 1.94 % or more: the third language makes the reader more general still.
      Within 1.94 % either way: taught in turn, it does not.  Higher: taught in turn, it makes the reader narrower.
  B3. After the first epoch (8 MB): the start from M against H.  Lower by 3 % or more: faster than from scratch
      again; by 1 to 3 %: a little faster; by less than 1 %: not faster.
  S.  The mean over the first three epochs of the start from M+ against the start from M.  Lower by 0.97 % or more:
      the reader of three languages learns the fourth faster than the reader of two; within 0.97 % either way: the
      same; higher: slower.
  T.  A caveat if on the Hebrew test the answer of A3 or of K is another.
"""
import argparse
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
E, E1 = "enwik8__dev-dm-256-e11-foreign.keep", "enwik8__dev-dm-256-e11-foreign-seed1.keep"
R, M = "ruwik8__dev-dm-256-e11-foreign.keep", "mix__dev-dm-256-e22-foreign.keep"
N, MP = "elwik8__native-dm-256-e11.keep", "elwik8__from-mix-dm-256-e11.keep"
E33, N33 = "enwik8__rotate124-foreign-s256-depth2-dm-256-e33.keep", "elwik8__native-dm-256-e33.keep"
H, FROM_M, FROM_MP = "hewik8__native-dm-256-e11", "hewik8__from-mix-dm-256-e11", "hewik8__from-mixel-dm-256-e11"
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
    """{epoch: bits} of the Hebrew valid of a run of more140.py and the number of its RESULT line (None if none)."""
    epochs, result = {}, None
    for line in open(path):
        m = re.search(r"^epoch (\d+)  valid of hewik8 ([0-9.]+)", line)
        if m:
            epochs[int(m.group(1))] = float(m.group(2))
        m = re.search(r"^RESULT more140 .* valid of hewik8 ([0-9.]+)", line)
        if m:
            result = float(m.group(1))
    return epochs, result


def per(a, b):
    return 100.0 * (a / b - 1)


def rule_a3(m, singles):
    d = per(m, min(singles))
    return d, ("the answer A repeats on a fourth language" if d <= -2 * SEEDS else
               "the answer A does not repeat on a fourth language" if d < 2 * SEEDS else
               "the reader of two languages reads the fourth worse")


def rule_k(mp, m):
    d = per(mp, m)
    return d, ("the third language makes the reader more general still" if d <= -2 * SEEDS else
               "taught in turn, the third language does not make the reader more general" if d < 2 * SEEDS else
               "taught in turn, the third language makes the reader narrower")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", default=os.path.join(HERE, "logs"))
    args = ap.parse_args()
    log = lambda name: os.path.join(args.logs, name)  # noqa: E731
    zero, zero_test = read(log("read174-he-valid.log")), read(log("read174-he-test.log"))
    final, final_test = read(log("read174-he-final-valid.log")), read(log("read174-he-final-test.log"))
    h_run, h_result = run(log(H + ".log"))
    m_run, _ = run(log(FROM_M + ".log"))
    p_run, _ = run(log(FROM_MP + ".log"))
    # the checks of the programs
    assert abs(m_run[0] - zero[M][0]) < 2e-4, "M before teaching is not read as read136.py reads it"
    assert abs(p_run[0] - zero[MP][0]) < 2e-4, "M+ before teaching is not read as read136.py reads it"
    assert sorted(h_run) == list(range(1, 12)), "H has not its 11 epochs"
    assert sorted(m_run)[:4] == [0, 1, 2, 3] and sorted(p_run)[:4] == [0, 1, 2, 3], "a start has not its 3 epochs"
    assert h_result is not None and abs(final[H + ".keep"][0] - h_result) < 2e-4, "H is not read as it left its run"
    sizes = {v[2] for v in list(zero.values()) + list(final.values())}
    assert len(sizes) == 1 and len(zero) == 8 and len(zero_test) == 8, "the cells are not eight of one size"
    h, z = final[H + ".keep"][0], {k: v[0] for k, v in zero.items()}
    print("dm-256, %d weights; the Hebrew valid (hewik8), every cell with the Hebrew memory and the Hebrew library:" % sizes.pop())
    print("  without teaching, one language: E %.4f (the second seed %.4f), R %.4f, N %.4f; two: M %.4f; three in "
          "turn: M+ %.4f; taught on it from scratch (H) %.4f" % (z[E], z[E1], z[R], z[N], z[M], z[MP], h))
    print("  from H: E %+.2f %%, R %+.2f %%, N %+.2f %%, M %+.2f %%, M+ %+.2f %%" % tuple(
        per(z[k], h) for k in (E, R, N, M, MP)))
    a, word_a = rule_a3(z[M], [z[E], z[R], z[N]])
    print("  A3: %s (M is %+.2f %% from the best cell of one language)" % (word_a, a))
    k, word_k = rule_k(z[MP], z[M])
    print("  K: %s (M+ is %+.2f %% from M)" % (word_k, k))
    print("  more steps on one language, for reading: E33 %.4f (%+.2f %% from E), N33 %.4f (%+.2f %% from N)" % (
        z[E33], per(z[E33], z[E]), z[N33], per(z[N33], z[N])))
    print("  by epoch, the Hebrew valid:")
    print("     H        " + " ".join("%.4f" % h_run[e] for e in range(1, 12)))
    print("     from M   " + " ".join("%.4f" % m_run[e] for e in range(1, 4)) + "   (before: %.4f)" % m_run[0])
    print("     from M+  " + " ".join("%.4f" % p_run[e] for e in range(1, 4)) + "   (before: %.4f)" % p_run[0])
    b = per(m_run[1], h_run[1])
    word = "the fourth language is learnt faster than from scratch again" if b <= -3 else \
        "the fourth language is learnt a little faster than from scratch" if b <= -1 else \
        "the fourth language is not learnt faster than from scratch"
    reach = [e for e in range(1, 12) if h_run[e] <= m_run[1]]
    print("  B3: %s (after the first 8 MB the start from M is %+.2f %% from H, the start from M+ %+.2f %%; H gets to "
          "the start from M %s)" % (word, b, per(p_run[1], h_run[1]),
                                    ("after epoch %d" % reach[0]) if reach else "in none of its 11 epochs"))
    s = sum(per(p_run[e], m_run[e]) for e in (1, 2, 3)) / 3
    word = "the reader of three languages learns the fourth faster than the reader of two" if s <= -SEEDS else \
        "the readers of three languages and of two learn the fourth the same" if s < SEEDS else \
        "the reader of three languages learns the fourth slower than the reader of two"
    print("  S: %s (over the first three epochs the start from M+ is %+.2f %% from the start from M on average)" % (word, s))
    t, ht = {k: v[0] for k, v in zero_test.items()}, final_test[H + ".keep"][0]
    at, word_at = rule_a3(t[M], [t[E], t[R], t[N]])
    kt, word_kt = rule_k(t[MP], t[M])
    print("  T: the Hebrew test: without teaching E %.4f, R %.4f, N %.4f, M %.4f (%+.2f %% from the best of one "
          "language), M+ %.4f (%+.2f %% from M); H %.4f%s%s" % (
              t[E], t[R], t[N], t[M], at, t[MP], kt, ht,
              "" if word_at == word_a else " -- a caveat: on the test the answer of A3 is: " + word_at,
              "" if word_kt == word_k else " -- a caveat: on the test the answer of K is: " + word_kt))


if __name__ == "__main__":
    main()
