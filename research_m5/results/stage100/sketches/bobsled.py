# bobsled track: 0 ice (a count, 1 at the start), 1 on the track (a count), 2 fast less slow (a difference);
# tests: 0-2 the numbers, 3 the switch, 4 'ice at least 2', 5 'ice at least 3'
SKETCH = {"key": (3, (2,), 0, 0, 2, False), "kinds": ["count", "count", "diff"], "sizes": [1],
          "moves": [[1], [1, 2], [0], [0]],             # launch, arrive, frost, sun
          "reads": [[], [1, 4], [5], [0]],
          "sets": [[], [], [], []], "oreads": [2]}
