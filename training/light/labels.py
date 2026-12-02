"""Hand labels for the Lighting photos: for each photo, the washers, grey caps and white pins that are PRESENT.
An int is a candidate box number from candidates.py (data/cands/<name>.jpg); a list is [x1, y1, x2, y2] drawn by hand,
in the 1000 px (long side) copy. G3 is the front of the lamp and is left out.
Expected on a good lamp: 2 washers (round + oval), 4 grey caps, 2 white pins."""
CLASSES = ['washer', 'grey_cap', 'white_pin']
EXPECTED = {'washer': 2, 'grey_cap': 4, 'white_pin': 2}
L = {
    'G0': ([[122, 195, 198, 242], 4], [9, 16, 18, 24], [27, 25]),
    'G1': ([[163, 218, 240, 262], 3], [6, 16, 19, 14], [22, 20]),
    'G2': ([[165, 228, 240, 268], 3], [6, 16, 19, 14], [22, 20]),
    'G5': ([1, 14], [3, 6, 8, 13], [5, 12]),
    'G4': ([22, 18], [7, 8, 11, 15], [4, 5]),
    'G6': ([15, 14], [3, 6, 7, 10], [0, 1]),
    'G7': ([15, 14], [3, 6, 7, 10], [0, 1]),
    'G8': ([19, 0], [4, [547, 676, 577, 708], 16, [459, 795, 493, 830]], [6, 17]),
    'G9': ([0, 1], [5, 12, 15, 17], [18, 19]),
    'G10': ([8, 19], [2, 9, 10, 16], [0, 14]),
    'G11': ([29, 0], [7, 15, 20, 21], [4, 19]),
    'G12': ([0, 1], [7, 14, 16, 19], [22, 23]),
    'G13': ([22, 0], [3, 12, 16, 17], [2, 18]),
    'B0': ([4, 20], [2, 11, 12], [1, 16]),                 # grey cap missing (below the white socket)
    'B1': ([[105, 180, 180, 225], 4], [8, 16, 18], [27, 25]),  # grey cap missing (right of the grey socket)
    'B2': ([[165, 245, 240, 288], 4], [8, 16, 21], [24, 23]),  # grey cap missing (right of the white socket)
    'B3': ([0, 3], [11, 23, 26], [29, 28]),                # grey cap missing (above the grey socket)
    'B4': ([0, 3], [13, 22, 25], [28, 27]),                # grey cap missing (above the grey socket)
    'B5': ([0, 1], [11, 22, 28], [31, 30]),                # grey cap missing (above the grey socket)
    'B7': ([], [4, 11, 16, 17], [3, 19]),                  # both washers missing
    'B6': ([0, 2], [22, 20, 26], [31, 29]),                # grey cap missing (above the yellow socket)
    'B9': ([0], [6, 12, 18, 19], [3, 20]),                 # oval washer missing
    'B8': ([24], [6, 13, 18, 19], [3, 20]),                # round washer missing
}
