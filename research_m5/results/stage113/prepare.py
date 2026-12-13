"""Stage 113: the folders of enwik8 for lm113.py.

enwik8 is the first 10^8 bytes of an English Wikipedia dump (Mahoney).  The
standard split is by bytes: the first 90 MB to learn from, the next 5 MB to
choose by, the last 5 MB to test on.  It is kept exactly.  Inside each part a
document begins where a line "  <page>" begins (the first document of the
valid and of the test part is the end of an article cut by the split).

  enwik8      train = bytes 0..8 MB (the network is taught on these),
              more  = bytes 8..90 MB (only counted into the memory),
              valid = bytes 90..91 MB, test = bytes 95..100 MB (the standard test)
  enwik8-dev  the same train and more, valid = bytes 90..91 MB,
              test = bytes 92.5..95 MB: a part of the standard valid, so that
              everything is chosen without looking at the standard test.

With MX_TRAIN_MB=N (for a graphics card with much memory) the network is
taught on the first N MB instead of 8 and the folders are called
enwik8-tN and enwik8-tN-dev; the memory still holds all 90 MB.

    python prepare.py PATH/enwik8
"""
import hashlib
import json
import os
import sys

import numpy as np

SHA256 = "2b49720ec4d78c3c9fabaee6e4179a5e997302b3a70029f30f2d582218c024a8"
MB = 10 ** 6
TRAIN = int(os.environ.get("MX_TRAIN_MB", "8")) * MB
SUFFIX = "" if TRAIN == 8 * MB else "-t%d" % (TRAIN // MB)
HERE = os.path.dirname(os.path.abspath(__file__))


def write(folder, name, x, first_source):
    """One split: the bytes, the ends of the documents, a source per document."""
    starts = [0]
    at = x.find(b"\n  <page>")
    while at >= 0:
        if at + 1 > starts[-1]:
            starts.append(at + 1)
        at = x.find(b"\n  <page>", at + 1)
    starts = [s for s in starts if s < len(x)]
    ends = np.array(starts[1:] + [len(x)], dtype=np.int64)
    src = np.arange(first_source, first_source + len(ends), dtype=np.int32)
    np.frombuffer(x, dtype=np.uint8).tofile(os.path.join(folder, name + ".bin"))
    ends.tofile(os.path.join(folder, name + ".idx"))
    src.tofile(os.path.join(folder, name + ".src"))
    return dict(bytes=len(x), documents=len(ends), sha256=hashlib.sha256(x).hexdigest()), first_source + len(ends)


def main():
    data = open(sys.argv[1], "rb").read()
    assert len(data) == 10 ** 8 and hashlib.sha256(data).hexdigest() == SHA256, "not enwik8"
    parts = {"enwik8" + SUFFIX: dict(train=(0, TRAIN), more=(TRAIN, 90 * MB), valid=(90 * MB, 91 * MB), test=(95 * MB, 100 * MB)),
             "enwik8" + SUFFIX + "-dev": dict(train=(0, TRAIN), more=(TRAIN, 90 * MB), valid=(90 * MB, 91 * MB),
                                test=(92 * MB + MB // 2, 95 * MB))}
    for corpus, splits in parts.items():
        folder = os.path.join(HERE, "data", corpus)
        os.makedirs(folder, exist_ok=True)
        meta, source = {"corpus": corpus, "enwik8_sha256": SHA256}, 0
        for name in ("train", "more", "valid", "test"):
            a, b = splits[name]
            meta[name], source = write(folder, name, data[a:b], source)
            meta[name]["range"] = [a, b]
        json.dump(meta, open(os.path.join(folder, "meta.json"), "w"), indent=1)
        print(corpus, {k: (v["bytes"], v["documents"]) for k, v in meta.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()
