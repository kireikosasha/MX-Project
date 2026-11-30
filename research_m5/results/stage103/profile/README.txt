Stage 103: where the time of progs.py goes (the bathhouse, the pinball arcade, the marble workshop of pool 100), one
shape at a time: the ceiling of the price rising from the least price by 4, the program checked on all heard (300
stories of 1-4 symbols, 10 of 60-120), the 10 shallowest beginnings it answers wrongly added. Each a single process on
one core, other runs on the other cores.

The engine and the formulas
- The program as bit-vectors in z3, the price an adder of 12 bits: no program under 60 in 300 s even on the bathhouse.
  The same formulas bit-blasted (z3) and solved by CaDiCaL 1.9.5 or glucose 4: 42-48 s on 5 beginnings, 83 s on 21;
  z3's own SAT 17 s and 40 s. The price as an adder is what is hard.
- As clauses written here (one-hot choices, numbers in binary, the price by a totalizer): the bathhouse's program by hand
  is checked in 0.1 s; a solve under one ceiling on 139 beginnings 65-76 s (a fork of CaDiCaL per solve, nothing
  learnt kept).
- The ceiling rising from the bound in one kept solver: the bathhouse found at its price, 28, in 150-250 s (two numbers);
  with four numbers 211 s.

What is hard (seconds to the bathhouse's program, two numbers)
| what is given                       | seconds |
|-------------------------------------|---------|
| nothing                             | 150-250 |
| the display (the table of words)    | 1       |
| the moves of every symbol           | 1       |
| only the plain moves allowed        | 166     |
Either half alone is found at once; together they are slow.

The hint 'the number shown is the first number' (the pinball arcade)
| shape                               | seconds to the program, price 29 |
|-------------------------------------|----------------------------------|
| four numbers, no hint               | not in 720 s                     |
| four numbers, the hint              | 417                              |
| four numbers, the hint, plain moves | 134                              |
| three numbers, the hint             | 77-161 (CaDiCaL 1.5.3, glucose 4, CaDiCaL 1.9.5) |
The number of numbers matters more than the moves allowed.

In the search over all shapes (explain) the hinted shape of three numbers reached the price 29 in 147-294 s of its own
time but with 169 beginnings, not 90-130 as alone, and did not find it in 720 s: every shape gathers its own
counterexamples, and a proof that there is nothing under a price is slower the more beginnings it is over.
