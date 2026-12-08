"""Sanity check: the GOOD/BAD rule of train_light2.py applied to the hand labels must agree with the folder (good/bad)."""
import train_light2 as T
from labels2 import boxes2, truth_good
bad = []
for n in T.NAMES:
    c, l, miss = T.judge(boxes2(n))
    if l != truth_good(n) or c != truth_good(n): bad.append((n, c, l, miss))
print(len(T.NAMES), 'photos; folds', [len(f) for f in T.FOLDS])
print('rule disagrees with truth:', bad)
for n in ['X20', 'X26', 'X37', 'X40', 'X14', 'X33', 'X46', 'X49']: print(n, T.judge(boxes2(n))[2])
