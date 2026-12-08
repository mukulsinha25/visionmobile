"""Second batch of photos (Dec 8): Lighting/Good Light/shared image (12-22).jpeg -> S<n>, Lighting/Bad Light/shared image (11-49).jpeg -> X<n>.
Good (13) is a byte-identical copy of (12) and is left out. Bad photos 20, 26, 37, 40 have a round washer in the oval washer's spot
(user: all swapped washers are BAD; an empty washer slot is BAD; an oval washer in the round spot would be BAD too)."""
import os
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../Lighting')
NEW2 = {f'S{i}': os.path.join(ROOT, 'Good Light', f'shared image ({i}).jpeg') for i in range(12, 23) if i != 13}
NEW2.update({f'X{i}': os.path.join(ROOT, 'Bad Light', f'shared image ({i}).jpeg') for i in range(11, 50)})
SWAPPED = {'X20', 'X26', 'X37', 'X40'}
