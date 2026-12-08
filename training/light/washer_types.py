"""Split the old 'washer' labels into oval and round, by which layout spot each washer sits at.
In both reference layouts (G0, G8) spot 0 is the oval washer and spot 1 the round one (checked from the box shapes:
G0 76x47 vs 38x41, G8 44x76 vs 51x49). Prints each washer box with its size and type for checking by eye.
Writes data/washer_types.json: {photo: ['oval'|'round', ...]} in the order of L[photo][0]."""
import json, os
from labels import L
from layout import fit_any, layout_of, REFS, centers

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
layouts = [layout_of(r) for r in REFS]
out = {}
for n in L:
    f = centers(n)                       # washers first, in L order
    (_, _), M, m, P, scale, li = fit_any(layouts, f)
    spot_of = {fi: s for s, fi in m if fi is not None}
    types = []
    for k in range(len(L[n][0])):
        s = spot_of.get(k)
        types.append('oval' if s == 0 else 'round' if s == 1 else '?')
    out[n] = types
    print(n.ljust(4), ' '.join(f'{t}({f[k][3]:.0f})' for k, t in enumerate(types)))
json.dump(out, open(f'{D}/washer_types.json', 'w'), indent=1)
