"""A dry run of equal227.py decide on substitute answers: after the school <- the answers the reference gave before
it (stages 176 and 188); for NewsQA, which the reference has not read yet, <- the answers of words (stage 218).
All of them were read in their stages; nothing new is read.  Run from results/stage227 (or with MX_RESULTS set)."""
import json
import os
import subprocess
import sys

R = "/home/user/MX-Project/research_m5/results"
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "dry")
os.makedirs(os.path.join(D, "after"), exist_ok=True)
for src, name in ((R + "/stage176/data/gpt176.alone.jsonl", "gpt176.alone.jsonl"),
                  (R + "/stage188/data/gpt176.o1.jsonl", "gpt176.o1.jsonl"),
                  (R + "/stage188/data/gpt176.o2.jsonl", "gpt176.o2.jsonl")):
    dst = os.path.join(D, "after", name)
    if not os.path.lexists(dst):
        os.symlink(src, dst)
with open(R + "/stage218/data/answers/words.o3.jsonl") as fh, open(os.path.join(D, "after", "gpt176.o3.jsonl"), "w") as out:
    for line in fh:
        row = json.loads(line)
        out.write(json.dumps(dict(uuid=row["uuid"], answer=row["answer"])) + "\n")
before = [os.path.join(D, "after", "gpt176.%s.jsonl" % t) for t in ("alone", "o1", "o2", "o3")]
for part in ("dev", "test"):
    out = subprocess.run(
        [sys.executable, "-I", "-B", os.path.join(HERE, "equal227.py"), "decide", "--questions",
         R + "/stage218/data/questions.npz", "--pages", R + "/stage224/data/pages.npz", "--law",
         R + "/stage222/law.json", "--part", part, "--few", R + "/stage224/data/answers", "--all",
         R + "/stage218/data/answers", "--gold-news", R + "/stage218/data/gold-3.json", "--before"] + before +
        ["--after", os.path.join(D, "after"), "--cell", R + "/stage225/data/answers"] +
        (["--trial"] if part == "dev" else []), capture_output=True, text=True, env=dict(os.environ, MX_RESULTS=R))
    with open(os.path.join(D, part + ".txt"), "w") as fh:
        fh.write(out.stdout)
    print(part, "exit", out.returncode, out.stderr[-800:])
