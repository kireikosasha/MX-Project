"""Stage 157, a reference with no page: GPT-2 goes to the same school as in stage 149 with the paragraphs cut out of
its pages -- it is taught the questions of the taught part with their answers and nothing to read them from -- and
then answers the questions of the valid megabyte the same way: from its weights, with the earlier questions of the
page and their answers before it and no paragraph.  The teaching and the reading are tune149.py itself, unchanged
(the same aim, epochs, rate and batches; the epoch that reads the dev half cheapest is kept, and only with it the
test half is read, once); only the texts it is given differ.

    python3 -I tune157.py --model PATH/gpt2 --data ../stage145/data --out data/gpt157-gpt2.jsonl --epochs 3
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.environ.get("MX_RESULTS", os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(R, "stage149"))
import tune149  # noqa: E402

GAP = "\n\n"


def closed(text):
    """A page, or the text before an answer, with its paragraph cut out: the questions and the answers only."""
    assert GAP in text, "no question after the paragraph"
    return text.split(GAP, 1)[1]


def main():
    pages, questions = tune149.pages, tune149.gpt145.questions

    def closed_pages(data):
        texts = pages(data)
        out = [closed(t) for t in texts]
        tune149.log("TUNE157 no page: %d pages, %d characters with the paragraphs, %d without them" % (
            len(out), sum(map(len, texts)), sum(map(len, out))))
        return out

    def closed_questions(data):
        return [(p, closed(before), answer) for p, before, answer in questions(data)]

    tune149.pages, tune149.gpt145.questions = closed_pages, closed_questions
    tune149.main()


if __name__ == "__main__":
    main()
