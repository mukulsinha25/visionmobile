"""The production-line photos (Lighting/Good Light/Media (n).jpeg), named N<n>. Media 1-12: right-hand lamp, 13-21: left-hand lamp.
Media (2) and (7) are byte-identical copies of (1) and (6) and are left out."""
import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../Lighting/Good Light')
DUPLICATES = {2, 7}
NEW = {f'N{i}': os.path.join(ROOT, f'Media ({i}).jpeg') for i in range(1, 22) if i not in DUPLICATES}
def hand(name): return 'right' if int(name[1:]) <= 12 else 'left'
