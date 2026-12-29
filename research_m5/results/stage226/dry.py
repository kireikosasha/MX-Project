"""A dry run of loo226.py on substitute answers: base-X <- the file of X of stage 219 (the school of X with the
rehearsal of the home), X-few <- the file of X of stage 224 (words and 256 answers of X).  Both were read in their
stages; nothing new is read.  Run from results/stage226 (or with MX_RESULTS set)."""
import os
import subprocess
import sys

R = "/home/user/MX-Project/research_m5/results"
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "dry")
os.makedirs(os.path.join(D, "answers"), exist_ok=True)
for x in ("nq", "hotpot", "news", "re"):
    for t in ("alone", "o1", "o2", "o3"):
        for src, dst in ((R + "/stage219/data/answers/%s.%s.jsonl" % (x, t), "base-%s.%s.jsonl" % (x, t)),
                         (R + "/stage224/data/answers/%s.%s.jsonl" % (x, t), "%s-few.%s.jsonl" % (x, t))):
            dst = os.path.join(D, "answers", dst)
            if not os.path.lexists(dst):
                os.symlink(src, dst)
for part in ("dev", "test"):
    out = subprocess.run(
        [sys.executable, "-I", "-B", os.path.join(HERE, "loo226.py"), "decide", "--questions",
         R + "/stage218/data/questions.npz", "--pages", R + "/stage224/data/pages.npz", "--law",
         R + "/stage222/law.json", "--part", part, "--answers", os.path.join(D, "answers"), "--none-all",
         R + "/stage218/data/answers", "--none-few", R + "/stage224/data/answers", "--gold-news",
         R + "/stage218/data/gold-3.json"], capture_output=True, text=True, env=dict(os.environ, MX_RESULTS=R))
    with open(os.path.join(D, part + ".txt"), "w") as fh:
        fh.write(out.stdout)
    print(part, "exit", out.returncode, out.stderr[-600:])
