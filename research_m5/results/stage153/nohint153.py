"""Stage 153, the switch "a school where the place of a question says nothing" (stages 164, 166 and 168).  The people
who wrote the questions of SQuAD went through a paragraph from its start to its end, so on a page of the school the
number of lines above a question tells where its answer stands, and a reader taught there leans on it.  This program
puts the questions of every taught page of every school text of a work folder into a random order -- text164.py of
stage 164, run unchanged, the same seed for every text -- and writes the probes of the taught part again.  The real
questions of the valid megabyte of the first text are not touched.

The texts are changed in place, so the folder becomes the folder of a school without the hint: school/nohint.json
keeps the digest of every text before and after, and a text that is done is not done again; the probes of a text
as it was stay beside it (school-probes*.jsonl.asis).  The first text must come out as shuf8 of stage 164 and the
next four as the texts 2..5 of stage 168, byte for byte.

    python -I nohint153.py --school WORK/school
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEXT164 = os.path.join(HERE, "..", "stage164", "text164.py")
# the school texts with the questions of a page in a random order: shuf8 of stage 164, the texts 2..5 of stage 168
KNOWN = {
    1: "8f3c5c0febd9f782b4aca7259d563c899f6a88584c64a48ae818e42b873d48e6",
    2: "f426aa064ab691c3fef760a74bb7e918cbe15b10ccb17f37ece57af387996888",
    3: "b7067b228232fbfeb0701a65d663e2a206c8452a6d807834bb3ac99b27e2b00b",
    4: "701bf4957e0f7a75cd372d6d74cdfd145a34cafcd9ec04f369447f947e81eae6",
    5: "e6cebfbb6d718c4b5340b8cbe329380efc9b24205bcb389681b261f503566db9",
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def texts_of(folder):
    """(number, the text, its probes) of the school texts of a folder."""
    out = [(1, os.path.join(folder, "school8"), os.path.join(folder, "school-probes.jsonl"))]
    for name in sorted(os.listdir(folder)):
        m = re.fullmatch(r"school8-(\d+)", name)
        if m:
            n = int(m.group(1))
            out.append((n, os.path.join(folder, name), os.path.join(folder, "school-probes-%d.jsonl" % n)))
    for _, text, probes in out:
        assert os.path.isfile(text) and os.path.isfile(probes), "%s or %s is not there" % (text, probes)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--school", required=True, help="the folder of the school texts (WORK/school)")
    args = ap.parse_args()
    folder = os.path.abspath(args.school)
    note = os.path.join(folder, "nohint.json")
    done = {}
    if os.path.exists(note):
        with open(note) as fh:
            done = json.load(fh)
    tmp = os.path.join(folder, "nohint-tmp")
    for n, text, probes in texts_of(folder):
        name = os.path.basename(text)
        before = digest(text)
        if name in done and done[name]["sha256"] == before:
            print("nohint153: %s is done already (sha256 %s)" % (name, before), flush=True)
            continue
        assert name not in done, "%s is neither the text it was nor the text it became" % name
        asis = probes + ".asis"  # the probes of the text as it was: kept, so that a broken run can be done again
        if n in KNOWN and before == KNOWN[n] and os.path.exists(asis):
            done[name] = {"sha256": before}  # the run broke after the text was changed and before it was noted
            with open(note + ".tmp", "w") as fh:
                json.dump(done, fh, indent=1, sort_keys=True)
            os.replace(note + ".tmp", note)
            print("nohint153: %s is done already (sha256 %s)" % (name, before), flush=True)
            continue
        if not os.path.exists(asis):
            shutil.copyfile(probes, asis + ".tmp")
            os.replace(asis + ".tmp", asis)
        if os.path.isdir(tmp):
            shutil.rmtree(tmp)
        got = subprocess.run([sys.executable, "-I", TEXT164, "--school", text, "--probes", asis, "--out", tmp],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert got.returncode == 0, "text164.py failed on %s:\n%s" % (name, got.stdout)
        line = [x for x in got.stdout.split("\n") if x.startswith("shuf8: ")]
        assert len(line) == 1, got.stdout
        after = digest(os.path.join(tmp, "shuf8"))
        assert "sha256 " + after in line[0]
        assert n not in KNOWN or after == KNOWN[n], \
            "%s came out as %s, not as the text of stages 164 and 168 (%s)" % (name, after, KNOWN[n])
        with open(asis) as fh:
            rows = [json.loads(x) for x in fh]
        keep = [p for p in rows if p["split"] != "test"]
        with open(os.path.join(tmp, "shuf-probes.jsonl")) as fh:
            taught = [json.loads(x) for x in fh]
        assert len(taught) == len(rows) - len(keep)
        assert sorted(p["uuid"] for p in taught) == sorted(p["uuid"] for p in rows if p["split"] == "test")
        with open(os.path.join(tmp, "probes.jsonl"), "w") as fh:
            for p in keep + taught:
                fh.write(json.dumps(p, ensure_ascii=False) + "\n")
        os.replace(os.path.join(tmp, "probes.jsonl"), probes)
        os.replace(os.path.join(tmp, "shuf8"), text)
        done[name] = {"sha256": after, "was": before, "moved": sum(p["nth"] != p["was"] for p in taught),
                      "questions": len(taught)}
        with open(note + ".tmp", "w") as fh:
            json.dump(done, fh, indent=1, sort_keys=True)
        os.replace(note + ".tmp", note)
        shutil.rmtree(tmp)
        print("nohint153: %s: %s" % (name, line[0][len("shuf8: "):]), flush=True)
    print("nohint153 done: %d texts without the hint of the place" % len(done), flush=True)


if __name__ == "__main__":
    main()
