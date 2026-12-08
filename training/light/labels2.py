"""Labels with the washer split into oval and round (4 classes). Built from:
  - labels.py (first 42 photos): each old 'washer' typed by its layout spot (washer_types.py -> data/washer_types.json);
  - the second batch (new_photos2.py, Dec 8): S* good lamps from draft2.py (model boxes + blobs, checked by eye),
    X* bad lamps: the live model's grey cap and white pin boxes (checked by eye on data/cz2_*.jpg), washers typed by hand.
A round washer sitting in the oval washer's spot is labelled gasket_round (that is what it is); the layout check then
finds no oval washer at the oval spot, so the lamp is BAD.
    boxes2(name) -> [(cls, x1, y1, x2, y2)] in the 1000 px (long side) copy; path2(name) -> photo path."""
import json, os
from labels import L
from check_labels import boxes as old_boxes
CLASSES2 = ['gasket_oval', 'gasket_round', 'grey_cap', 'white_pin']
EXPECTED2 = {'gasket_oval': 1, 'gasket_round': 1, 'grey_cap': 4, 'white_pin': 2}
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
_types = json.load(open(f'{D}/washer_types.json'))
_draft = json.load(open(f'{D}/draft2.json'))
# Kept for the cv report: photos judged but not trained on. Empty now: X13, X15, X38, X45 have a round washer that looks
# grey and ring-shaped (user: "it is the light effect"), labelled as round washer below.
UNSURE = set()
# Round washer that the live model took for a grey cap (it is the top-most "cap" box): relabelled as round washer.
X_ROUND_FROM_CAP = {'X13', 'X38', 'X45'}
# X*: which model washer box (by its type) is a real washer, by eye; every other model washer box is wrong and dropped.
# 'round' = round washer at its own spot, 'swap' = round washer in the oval spot, 'oval' = oval washer at its spot.
X_WASHERS = {'X14': ['round'], 'X20': ['swap'], 'X26': ['swap'], 'X37': ['swap'], 'X40': ['swap'], 'X33': ['oval'],
             'X41': ['round'], 'X42': ['round'], 'X15': ['round']}
# X*: model grey-cap boxes on the empty round-washer mount (the hole looks like a cap), dropped. Index into the model's
# cap boxes sorted by y (top first): the mount is always the top-most.
X_FALSE_CAP_TOP = {'X12', 'X18', 'X26', 'X35', 'X36', 'X40', 'X43'}
# S*: corrections to the draft (blob picked on the lamp edge instead of the pin)
S_FIX = {'S21': {6: ('pin', 584, 211, 607, 245)}}
def path2(name):
    if name in L: return json.load(open(f'{D}/cands/{name}.json'))['path']
    return _draft_paths()[name]
def _draft_paths():
    from new_photos2 import NEW2
    return NEW2
def boxes2(name):
    if name in L:
        _, bx = old_boxes(name); t = iter(_types[name]); out = []
        for k, x1, y1, x2, y2 in bx:
            if k == 0: out.append((0 if next(t) == 'oval' else 1, x1, y1, x2, y2))
            else: out.append((k + 1, x1, y1, x2, y2))
        return out
    if name[0] == 'S':
        cls = {'oval': 0, 'round': 1, 'cap': 2, 'pin': 3}; fix = S_FIX.get(name, {}); out = []
        for i, l in enumerate(_draft[name]['labels']):
            nm, x1, y1, x2, y2 = fix.get(i, l)[:5]
            out.append((cls[nm], x1, y1, x2, y2))
        return out
    det = _draft[name]['det']; out = []
    caps = sorted([d for d in det if d[0] == 1], key=lambda d: d[2])
    if name in X_FALSE_CAP_TOP: caps = caps[1:]
    if name in X_ROUND_FROM_CAP: out.append((1, *caps[0][1:5])); caps = caps[1:]
    out += [(2, *d[1:5]) for d in caps]
    out += [(3, *d[1:5]) for d in det if d[0] == 2]
    ws = [d for d in det if d[0] == 0]
    kinds = X_WASHERS.get(name, [])
    if kinds:
        # the real washer is the model washer box nearest the mount we named: round mount = top-most, oval/swap = bottom-most
        for kind in kinds:
            d = min(ws, key=lambda d: d[2]) if kind == 'round' else max(ws, key=lambda d: d[2])
            out.append((0 if kind == 'oval' else 1, *d[1:5]))
    return out
def names2():
    from new_photos2 import NEW2
    return list(L) + [n for n in NEW2 if n not in UNSURE]
def truth_good(name): return name[0] in 'GNS'
