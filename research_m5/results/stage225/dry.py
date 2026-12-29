"""A check of the glue of whole225.py: the answers of the files with no net stand in for the answers over the cell."""
import os
import shutil

S = "SCRATCH/dry/answers/"
R = "/home/user/MX-Project/research_m5/results/"
os.makedirs(S, exist_ok=True)
for t in ("alone", "o1", "o2", "o3"):
    shutil.copy2(R + "stage218/data/answers/words.%s.jsonl" % t, S + "cell.%s.jsonl" % t)
    for k in ("nq", "hotpot", "news", "re"):
        shutil.copy2(R + "stage218/data/answers/%s.%s.jsonl" % (k, t), S + "%s.%s.jsonl" % (k, t))
        shutil.copy2(R + "stage224/data/answers/%s.%s.jsonl" % (k, t), S + "%s-few.%s.jsonl" % (k, t))
print(len(os.listdir(S)), "files")
