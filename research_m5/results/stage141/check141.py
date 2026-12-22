"""Stage 141: a check of the mixture of point141.py without the cell.

The cell is replaced by one whose probabilities are known for any text (every byte drawn from one fixed table), the
pointer by weights that depend only on the place of the point and on the candidate.  Then, for many places of small
texts:
  1. the probabilities the mixture gives to all 256 bytes that could stand at the place sum to one;
  2. the probability of a byte does not depend on the bytes after it;
  3. the blocks the points are read in do not change the answer;
  4. what the teaching counts (gain_of) is the sum over the bytes the reading counts (byte_ll).
Short words and few candidates are used so that long runs and the limit of candidates are met often.

    python check141.py
"""
import numpy as np
import torch

import point141

point141.MAXLEN, point141.CANDS = 4, 3


def weigh(points, pts):
    lo, hi, which, there, lead, clen = points.candidates(pts)
    cand = which + lo
    place = points.at[pts]
    logits = 2.5 * np.sin(12.9898 * place[:, None] + 78.233 * cand + 1.0)
    logits = np.where(there, logits, -np.inf)
    both = np.concatenate([1.5 + np.cos(3.7 * place)[:, None], logits], 1)
    top = both.max(1, keepdims=True)
    logw = both - top - np.log(np.exp(both - top).sum(1, keepdims=True))
    return logw, cand, there, lead, clen


def read(x, doc, table, batch):
    points = point141.Points(x, doc).fill(table[x])
    out, _ = point141.with_pointer(points, lambda pts: weigh(points, pts), batch)
    return out, points


def main():
    rng = np.random.default_rng(0)
    letters = np.frombuffer(b"ab \n.", dtype=np.uint8)
    q = rng.random(256) * 0.002
    q[letters] += np.array([0.3, 0.25, 0.3, 0.05, 0.08])
    table = np.log(q / q.sum())
    worst_sum, worst_future, worst_block, worst_gain, places = 0.0, 0.0, 0.0, 0.0, 0
    for trial in range(3):
        n = 48
        x = rng.choice(letters, size=n, p=[0.3, 0.25, 0.33, 0.04, 0.08]).astype(np.uint8)
        doc = (np.arange(n) >= rng.integers(10, 30)).astype(np.int32)  # two pages
        base, points = read(x, doc, table, 5)
        worst_block = max(worst_block, np.abs(read(x, doc, table, 64)[0] - base).max())
        # 4: the teaching's gain against the reading, for the points whose bytes are all in the text
        pts = np.arange(len(points.at))
        logw, _, _, lead, clen = weigh(points, pts)
        gain = point141.gain_of(points, pts, torch.from_numpy(logw).float(), lead, clen).numpy()
        diff = base - points.ll
        whole = points.at + points.span <= n - 1
        for i in np.flatnonzero(whole):
            covered = diff[points.at[i]:points.at[i] + points.span[i] + 1].sum()
            worst_gain = max(worst_gain, abs(covered - gain[i]))
        for j in range(n):
            total = 0.0
            for b in range(256):
                y = x.copy()
                y[j] = b
                total += np.exp(read(y, doc, table, 64)[0][j])
            worst_sum = max(worst_sum, abs(total - 1.0))
            y = x.copy()
            y[j + 1:] = rng.choice(letters, size=n - j - 1)
            worst_future = max(worst_future, abs(read(y, doc, table, 64)[0][j] - base[j]))
            places += 1
        changed = int((np.abs(base - points.ll) > 1e-9).sum())
        print("text %d: %d points, %d words, the pointer changes %d of %d bytes" % (
            trial, len(points.at), len(points.words), changed, n))
    print("CHECK141 %d places: the 256 probabilities sum to one within %.2e; a byte does not depend on what follows "
          "within %.2e; the blocks change nothing within %.2e; the teaching counts what the reading counts within %.2e" % (
              places, worst_sum, worst_future, worst_block, worst_gain))
    assert worst_sum < 1e-9 and worst_future < 1e-9 and worst_block < 1e-9 and worst_gain < 1e-4
    print("CHECK141 passed")


if __name__ == "__main__":
    main()
