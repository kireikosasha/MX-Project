"""Stage 175: the answers people gave to the questions of the dev set of SQuAD v1.1, by the id of the question --
every answer, not only the first one the texts of stage 145 hold.  The file of SQuAD is read as data.

    python -I gold175.py --dev dev-v1.1.json --out data/gold.json
"""
import argparse
import hashlib
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    with open(args.dev, "rb") as fh:
        raw = fh.read()
    gold = {}
    for article in json.loads(raw.decode("utf-8"))["data"]:
        for p in article["paragraphs"]:
            for q in p["qas"]:
                gold[str(q["id"])] = [str(a["text"]) for a in q["answers"]]
    assert gold and all(gold.values())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".new", "w") as fh:
        json.dump(gold, fh)
    os.replace(args.out + ".new", args.out)
    print("gold175: %d questions, %.2f answers a question, sha256 of the file %s: %s" % (
        len(gold), sum(map(len, gold.values())) / len(gold), hashlib.sha256(raw).hexdigest(), args.out))


if __name__ == "__main__":
    main()
