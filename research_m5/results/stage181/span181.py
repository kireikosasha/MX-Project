"""Stage 181: the third reader with the question read apart from the page.  The reader of stage 177 that gets nothing
of the two readings (span177.py --blind) still gets the question as the cell read it after the page: the words of the
question are the last words it goes over, and they are the words every word of the page is compared with -- and the
states of the cell at those words know the page.  Here every state at a word of the question is taken from another
text, where the cell read the question apart, with no page before it (apart8 of text181.py); nothing else is changed:
the same words in the same order, the same numbers of the search, the same reader, taught and read by span177.py.
The states at the words of a page then do not depend on the question, and a library can be read once.

    python span181.py teach --apart Q --apart-probes apart-probes.jsonl --counts C --school S [S ...]
                            --school-cache C [C ...] --dev D --dev-cache C --gold gold.json --out SPAN.pt
                            [--attend N] [--hidden H] [--layers L] [--epochs E] [--seed N] [--device auto]
    python span181.py read --apart Q --apart-probes apart-probes.jsonl --span SPAN.pt --counts C --states S
                           --cache C --out ANSWERS.jsonl [--part dev] [--device auto]

read takes any reader of span177.py: a reader taught with the question after the page reads it apart untaught.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "stage177"))
import span177 as K  # noqa: E402  (it puts the stages of the pointer on the path)

S, P, log = K.S, K.P, K.log


class Questions:
    """The kept states of the text where the questions stand apart, and where every question stands in it."""

    def __init__(self, folder, probes):
        self.points = S.states144.load(folder)
        for name in ("cum", "bytes", "inside"):  # what only the mixture needs
            delattr(self.points, name)
        self.starts, self.ends = self.points.at[self.points.words], self.points.ends
        with open(probes) as fh:
            self.where = {p["uuid"]: (p["at"], p["length"]) for p in map(json.loads, fh)}
        self.last = max(len(self.points.words) - 1, 0)
        self.made = {}

    def words(self, uuids):
        """The words of every question, as words of the text of questions: the first one and the one after the last
        (as point146.Words.line: at most LINE words back from the end)."""
        at = np.array([self.where[str(u)][0] for u in uuids], dtype=np.int64)
        end = at + np.array([self.where[str(u)][1] for u in uuids], dtype=np.int64)
        first = np.searchsorted(self.starts, at, side="left")
        last = np.searchsorted(self.ends, end, side="right")
        return np.maximum(first, last - P.LINE).astype(np.int64), last.astype(np.int64)

    def on(self, device, tables):
        """The rows of the states before and after every word and the states, on their devices (made once)."""
        key = (str(device), str(tables))
        if key not in self.made:
            put = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(tables)
            p = self.points
            self.made[key] = (put(p.q_row[p.words].astype(np.int64)), put(p.end_row.astype(np.int64)), put(p.table))
        return self.made[key]


class Apart(K.Kept):
    """span177.Kept with the question read apart: the states at the words of the question's line -- among the words
    the reader goes over and among those every word is compared with -- are those of the text of questions."""

    questions = None

    def __init__(self, text, attend, device, tables):
        super().__init__(text, attend, device, tables)
        points, cache, words = text[:3]
        put = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        line = words.line[cache["pts"]].astype(np.int64)
        first, last = self.questions.words(cache["uuid"])
        assert ((last - first) == (cache["nw"] - line)).all(), "a question has other words where it stands apart"
        self.qline, self.shift = put(line), put(first - line)  # the word w of a question is w + shift there
        self.abefore, self.aafter, self.atable = self.questions.on(device, tables)
        self.alast = self.questions.last

    def apart(self, rows):
        return self.atable[rows.to(self.atable.device)].to(self.device).float()

    def batch(self, sel):
        given, feats, asked, one, two, n, _, _ = super().batch(sel)
        t = torch.arange(given.shape[1], device=self.device)[None, :]
        w = self.nw[sel][:, None] - n[:, None] + t  # the word t of a row, as a word of the text
        b, i = torch.nonzero((w >= self.qline[sel][:, None]) & (t < n[:, None]), as_tuple=True)  # of the question
        a = (w[b, i] + self.shift[sel][b]).clamp(0, self.alast).to(self.abefore.device)
        given[b, i] = torch.cat([self.apart(self.abefore[a]), self.apart(self.aafter[a])], -1)
        line, line_on = None, None
        if self.attend:
            lw = self.qline[sel][:, None] + torch.arange(self.attend, device=self.device)[None, :]
            line_on = lw < self.nw[sel][:, None]
            a = (lw + self.shift[sel][:, None]).clamp(0, self.alast).to(self.aafter.device)
            line = self.apart(self.aafter[a]) * line_on[..., None]
        return given, feats, asked, one, two, n, line, line_on


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="what", required=True)
    t = sub.add_parser("teach")
    t.add_argument("--school", nargs="+", required=True, help="the kept states of the schools")
    t.add_argument("--school-cache", nargs="+", required=True, help="what span175.py collect kept for them")
    t.add_argument("--dev", required=True, help="the kept states of the text an epoch is chosen by")
    t.add_argument("--dev-cache", required=True)
    t.add_argument("--gold", required=True, help="the answers people gave (gold175.py)")
    t.add_argument("--attend", type=int, default=0, help="compare every word with so many words of the question")
    t.add_argument("--hidden", type=int, default=128)
    t.add_argument("--layers", type=int, default=1)
    t.add_argument("--kd", type=int, default=64)
    t.add_argument("--qd", type=int, default=32)
    t.add_argument("--fd", type=int, default=16)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--blocks", type=int, default=0, help="a trial: only so many blocks, picked at random")
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--span", required=True)
    r.add_argument("--states", required=True)
    r.add_argument("--cache", required=True)
    r.add_argument("--part", help="only the answers of this half (a trial: dev)")
    for p in (t, r):
        p.add_argument("--apart", required=True, help="the kept states of the text where the questions stand apart")
        p.add_argument("--apart-probes", required=True, help="where every question stands in it (text181.py)")
        p.add_argument("--counts", required=True)
        p.add_argument("--out", required=True)
        p.add_argument("--device", default="auto", help="auto: the card if there is one")
        p.add_argument("--tables", default="same", choices=("same", "cpu"),
                       help="where the states of the cell are kept: on the device of the reader or in the memory")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    Apart.questions = Questions(args.apart, args.apart_probes)
    K.Kept = Apart
    log("SPAN181 the question is read apart: %d questions stand in %s, %d words" % (
        len(Apart.questions.where), os.path.basename(args.apart.rstrip("/")), len(Apart.questions.starts)))
    if args.what == "teach":  # the reader of stage 177 that gets nothing of the two readings, all the schools
        args.blind, args.pick, args.school_probes = True, "all", None
        return K.teach(args)
    return K.read(args)


if __name__ == "__main__":
    main()
