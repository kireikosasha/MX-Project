# cider press: 0 hopper, 1 vat, 2 bottles (counts); tests: 0-2 the numbers, 3 the switch, 4.. (number, at least 2/3/4)
SKETCH = {"key": (3, (2,), 0, 0, 2, True), "kinds": ["count", "count", "count"], "sizes": [1],
          "moves": [[0], [0], [0, 1], [1, 2]],          # apple, wasp, crank, bottle
          "reads": [[], [0], [0], [4 + 3 * 1 + 0]],     # bottle reads 'vat at least 2'
          "sets": [[], [], [], []], "oreads": []}
