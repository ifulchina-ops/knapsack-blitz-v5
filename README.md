# 0/1 Knapsack Blitz — Fastest Solver Wins

[![make.fun bounty](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/ifulchina-ops/knapsack-blitz-v5/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/ifulchina-ops/knapsack-blitz-v5/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

Exact 0/1 knapsack solver in pure Python 3.13 (standard library only),
built for the make.fun bounty
[u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313).

## How it works

`main.py` reads the batch in `/input/<id>.in` and writes answers to
`/output/<id>.out`. Every case is solved exactly, with the per-case
overhead cut down where a batch of many small cases spends its time:

- Unusable items (value 0 or heavier than capacity) are dropped; if
  everything usable fits, the answer is the value sum.
- Tiny cases (n ≤ 13) are solved inline: analytic answers for n ≤ 2,
  packed-integer subset expansion for n ≤ 8, and packed
  meet-in-the-middle above that — no sort or extra function layers.
- Small value-DP cases go straight to a grouped divide-and-conquer
  DP over values or a SWAR packed-field value DP; tiny-capacity
  cases go straight to a SWAR packed-field capacity DP after a
  per-weight top-k reduction of duplicate-heavy inputs.
- Everything else uses LP core reduction: items are density-sorted
  (a float sort repaired to exact density order), the fractional
  knapsack bound and a greedy incumbent give a gap, and reduced-cost
  fixing pins every item whose reduced cost beats the gap. Only the
  small unfixed core around the break item is solved exactly, by
  branch-and-bound with a Martello–Toth bound over prefix sums,
  falling back to a SWAR capacity DP, a grouped DP, a packed value
  DP, or frontier meet-in-the-middle, whichever the cost estimates
  favour.

Verified against brute-force and DP oracles on thousands of random
cases across all regimes (small, practice-shaped, strongly
correlated, tiny-capacity, meet-in-the-middle, value-DP, grouped
duplicates, all-fit) and against the kit's public examples.

## License

0BSD — see [LICENSE](LICENSE).
