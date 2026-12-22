"""Stage 140: the rules of README, named before any number on the Greek text.

dm-256 readers (1.36 M weights).  E is taught on enwik8 (stage 123), R on ruwik8 (stage 136), M on both (stage 137);
they read the Greek valid as they are.  N is taught on elwik8 from scratch (11 epochs), M+ starts with the weights of
M and R+ with those of R, with the same schedule (R+ for the first 3 epochs only).

  A.  Without teaching: M against the better of E and R on the Greek valid, in per cent of the bits.  Lower by 1.94 %
      or more (two spreads of seeds): two languages make the reader more general.  Within 1.94 % either way: they do
      not.  Higher: worse.
  B1. The Greek valid after the first epoch (8 MB): M+ against N.  Lower by 3 % or more: the third language is learnt
      faster than from scratch; by 1 to 3 %: a little faster; by less than 1 %: not faster.
  B2. The mean over the first three epochs of M+ against R+.  Lower by 0.97 % or more: the reader of two languages
      learns the third faster than the reader of one; within 0.97 % either way: the same; higher: slower.
  C.  The kept cells after 11 epochs, M+ against N: within 0.97 % either way there is no difference at the end; M+
      lower: better at the end too; higher: the old languages are in the way.
  D.  The English valid of the kept M+ against M (1.1420): up to 0.97 % higher it does not forget, above it forgets.
  E.  A caveat if on the Greek test the answer of A or of C is another.
"""
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "logs")
E, E1 = "enwik8__dev-dm-256-e11-foreign.keep", "enwik8__dev-dm-256-e11-foreign-seed1.keep"
R, M = "ruwik8__dev-dm-256-e11-foreign.keep", "mix__dev-dm-256-e22-foreign.keep"
N, MP, RP = "elwik8__native-dm-256-e11", "elwik8__from-mix-dm-256-e11", "elwik8__from-ru-dm-256-e11"
SEEDS, M_ENGLISH, R_ENGLISH = 0.97, 1.1420, 1.2551


def read(name):
    out = {}
    for line in open(os.path.join(LOGS, name)):
        m = re.search(r"READ136 (\S+) \((\d+) weights\) .* reads \S+ \S+: ([0-9.]+), without the long copies "
                      r"\(([0-9.]+) % of the places\) ([0-9.]+)", line)
        if m:
            out[m.group(1)] = float(m.group(3)), float(m.group(5)), int(m.group(2))
    return out


def run(name):
    """{epoch: {text: bits}} of a run of more140.py and the valid numbers of its RESULT line (None if it has none)."""
    epochs, result = {}, None
    for line in open(os.path.join(LOGS, name + ".log")):
        m = re.search(r"^epoch (\d+)  valid (of .*)$", line)
        if m:
            epochs[int(m.group(1))] = {t: float(b) for t, b in re.findall(r"of (\S+) ([0-9.]+)", m.group(2))}
        m = re.search(r"^RESULT more140 .* valid (of .*) minutes", line)
        if m:
            result = {t: float(b) for t, b in re.findall(r"of (\S+) ([0-9.]+)", m.group(1))}
    return epochs, result


def per(a, b):
    return 100.0 * (a / b - 1)


def rule_a(m, e, r):
    d = per(m, min(e, r))
    return d, ("two languages make the reader more general" if d <= -2 * SEEDS else
               "two languages do not make the reader more general" if d < 2 * SEEDS else
               "the reader of two languages reads the third worse")


def rule_c(mp, n):
    d = per(mp, n)
    return d, ("there is no difference at the end" if abs(d) < SEEDS else
               "it is better at the end too" if d < 0 else "the old languages are in the way")


def main():
    zero, zero_test = read("read140-el-valid.log"), read("read140-el-test.log")
    final, final_test = read("read140-el-final-valid.log"), read("read140-el-final-test.log")
    english = read("read140-en-valid.log")
    n_run, n_result = run(N)
    m_run, m_result = run(MP)
    r_run, _ = run(RP)
    # the checks of the programs
    assert abs(m_run[0]["elwik8"] - zero[M][0]) < 2e-4, "M before teaching is not read as read136.py reads it"
    assert abs(r_run[0]["elwik8"] - zero[R][0]) < 2e-4, "R before teaching is not read as read136.py reads it"
    assert abs(m_run[0]["enwik8"] - M_ENGLISH) < 2e-4 and abs(english[M][0] - M_ENGLISH) < 2e-4, (
        "M does not read the English valid as it left stage 137")
    assert abs(final[N + ".keep"][0] - n_result["elwik8"]) < 2e-4, "N is not read as it left its run"
    assert abs(final[MP + ".keep"][0] - m_result["elwik8"]) < 2e-4, "M+ is not read as it left its run"
    assert abs(english[MP + ".keep"][0] - m_result["enwik8"]) < 2e-4, "M+ does not read English as it left its run"
    assert len({v[2] for v in list(zero.values()) + list(final.values())}) == 1, "the cells are not of one size"
    assert sorted(n_run) == list(range(1, 12)) and sorted(m_run) == list(range(0, 12)) and sorted(r_run)[:4] == [0, 1, 2, 3]
    n, mp = final[N + ".keep"][0], final[MP + ".keep"][0]
    print("dm-256, %d weights; the Greek valid (elwik8), every cell with the Greek memory and the Greek library:" % zero[M][2])
    print("  without teaching: E %.4f (the second seed %.4f), R %.4f, M %.4f; taught on it from scratch (N) %.4f" % (
        zero[E][0], zero[E1][0], zero[R][0], zero[M][0], n))
    print("  from N: E %+.2f %%, R %+.2f %%, M %+.2f %%" % (per(zero[E][0], n), per(zero[R][0], n), per(zero[M][0], n)))
    a, word_a = rule_a(zero[M][0], zero[E][0], zero[R][0])
    print("  A: %s (M is %+.2f %% from the better of E and R)" % (word_a, a))
    print("  by epoch, the Greek valid:")
    print("     N  " + " ".join("%.4f" % n_run[k]["elwik8"] for k in range(1, 12)))
    print("     M+ " + " ".join("%.4f" % m_run[k]["elwik8"] for k in range(1, 12)) + "   (before: %.4f)" % m_run[0]["elwik8"])
    print("     R+ " + " ".join("%.4f" % r_run[k]["elwik8"] for k in range(1, 4)) + "   (before: %.4f)" % r_run[0]["elwik8"])
    b1 = per(m_run[1]["elwik8"], n_run[1]["elwik8"])
    word = "the third language is learnt faster than from scratch" if b1 <= -3 else \
        "the third language is learnt a little faster than from scratch" if b1 <= -1 else \
        "the third language is not learnt faster than from scratch"
    reach = [k for k in range(1, 12) if n_run[k]["elwik8"] <= m_run[1]["elwik8"]]
    print("  B1: %s (after the first 8 MB M+ is %+.2f %% from N; N gets there %s)" % (
        word, b1, ("after epoch %d" % reach[0]) if reach else "in none of its 11 epochs"))
    b2 = sum(per(m_run[k]["elwik8"], r_run[k]["elwik8"]) for k in (1, 2, 3)) / 3
    word = "the reader of two languages learns the third faster than the reader of one" if b2 <= -SEEDS else \
        "the readers of two languages and of one learn the third the same" if b2 < SEEDS else \
        "the reader of two languages learns the third slower than the reader of one"
    print("  B2: %s (over the first three epochs M+ is %+.2f %% from R+ on average)" % (word, b2))
    c, word_c = rule_c(mp, n)
    print("  C: %s (the kept M+ %.4f, N %.4f: %+.2f %%)" % (word_c, mp, n, c))
    en = english[MP + ".keep"][0]
    d = per(en, M_ENGLISH)
    print("  D: %s (the English valid of the kept M+ %.4f against %.4f of M: %+.2f %%; %.0f %% of the way to the "
          "reader that was never taught English, %.4f)" % (
              "it does not forget" if d <= SEEDS else "it forgets", en, M_ENGLISH, d,
              100 * (en - M_ENGLISH) / (R_ENGLISH - M_ENGLISH), R_ENGLISH))
    print("     the English valid of M+ by epoch: " + " ".join("%.4f" % m_run[k]["enwik8"] for k in range(0, 12)))
    at, word_t = rule_a(zero_test[M][0], zero_test[E][0], zero_test[R][0])
    ct, word_ct = rule_c(final_test[MP + ".keep"][0], final_test[N + ".keep"][0])
    print("  E: the Greek test: without teaching E %.4f, R %.4f, M %.4f (M is %+.2f %% from the better); the kept M+ "
          "%.4f, N %.4f (%+.2f %%)%s%s" % (
              zero_test[E][0], zero_test[R][0], zero_test[M][0], at, final_test[MP + ".keep"][0],
              final_test[N + ".keep"][0], ct,
              "" if word_t == word_a else " -- a caveat: on the test the answer of A is: " + word_t,
              "" if word_ct == word_c else " -- a caveat: on the test the answer of C is: " + word_ct))


if __name__ == "__main__":
    main()
