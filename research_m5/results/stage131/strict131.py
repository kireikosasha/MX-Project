"""Stage 131: the strict masks.  mask131.py with a run of one place counted as a copy: every place of valid and of the
test whose context of 64 bytes is known to the foreign text and not to the cell's own training text.  The bits
without these places are the gain that no verbatim piece of 64 bytes or more can explain.

    python strict131.py --enwik8 PATH/enwik8 --enwik9 PATH/enwik9 --more PATH/more-clean.xml --out data/strict
"""
import mask131

mask131.LONG = 1

if __name__ == "__main__":
    mask131.main()
