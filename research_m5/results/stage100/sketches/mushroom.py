# mushroom farm: 0 humidity, 1 blocks, 2 harvested (counts); tests: 0-2 the numbers, 3 the switch, 4 'humidity at least 2'
SKETCH = {"key": (3, (2,), 0, 0, 2, True), "kinds": ["count", "count", "count"], "sizes": [1],
          "moves": [[1], [0, 1], [0], [1, 2]],          # spawn, mist, fan, pick
          "reads": [[], [4, 1], [0], [0, 1]],
          "sets": [[], [], [], []], "oreads": []}
