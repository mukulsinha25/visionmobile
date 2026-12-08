"""Write hand-label boxes of some photos to data/scratch/boxes.json for data/scratch/assess_test.ts (the app's assess()).
Also makes an 'opposite swap' case from S12: the oval and round washer boxes exchange places (oval washer in the round spot)."""
import json, os
from labels2 import boxes2
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
out = {n: [list(map(float, b)) for b in boxes2(n)] for n in ['S12', 'G0', 'N13', 'X20', 'X26', 'X37', 'X40', 'X14', 'X33', 'X46', 'B0']}
b = [list(x) for x in out['S12']]
o = next(x for x in b if x[0] == 0); r = next(x for x in b if x[0] == 1)
oc = ((o[1] + o[3]) / 2, (o[2] + o[4]) / 2); rc = ((r[1] + r[3]) / 2, (r[2] + r[4]) / 2)
o2 = [0, o[1] - oc[0] + rc[0], o[2] - oc[1] + rc[1], o[3] - oc[0] + rc[0], o[4] - oc[1] + rc[1]]
r2 = [1, r[1] - rc[0] + oc[0], r[2] - rc[1] + oc[1], r[3] - rc[0] + oc[0], r[4] - rc[1] + oc[1]]
out['S12swap'] = [x for x in b if x[0] > 1] + [o2, r2]
out['S12oval_in_round'] = [x for x in b if x[0] > 1] + [o2]    # round washer gone, oval washer moved to the round spot
json.dump(out, open(f'{D}/scratch/boxes.json', 'w'))
