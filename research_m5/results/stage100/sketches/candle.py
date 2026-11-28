# candle factory: 0 bare, 1 ready, 2 packed (counts), a switch of 2 (the pot hot); tests: 0-2 the numbers, 3 the switch
SKETCH = {"key": (3, (2,), 1, 0, 0, True), "kinds": ["count", "count", "count"], "sizes": [2],
          "moves": [[0], [], [0, 1], [1, 2]],           # wick, heat, dip, pack
          "reads": [[], [], [3], [1]],
          "sets": [[], [0], [0], []], "oreads": []}
