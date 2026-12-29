"""A dry check of the rule prints of few224.py: the branch of the test parts is run over the DEV questions (the test
parts are not touched), with the answers of stage 218 standing for the files of this stage.

    python dry-test.py RESULTS PAGES [SMALL-ANSWERS]
"""
import os
import sys

R = sys.argv[1]
os.environ["MX_RESULTS"] = R
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import few224 as F  # noqa: E402

orig = F.P.Route.at
F.P.Route.at = lambda self, k, *roles: orig(self, k, *["dev" if r == "test" else r for r in roles])
full = os.path.join(R, "stage218/data/answers")
sys.argv = ["few224.py", "decide", "--questions", os.path.join(R, "stage218/data/questions.npz"), "--pages",
            sys.argv[2], "--law", os.path.join(R, "stage222/law.json"), "--part", "test", "--answers",
            sys.argv[3] if len(sys.argv) > 3 else full, "--full", full, "--gold-news",
            os.path.join(R, "stage218/data/gold-3.json")]
F.main()
