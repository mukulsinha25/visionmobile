"""Fake camera video for an end-to-end app test (data/scratch/stand.y4m, 1080x1920 portrait, 5 fps): photos placed as a
phone on a stand sees them (lamp about 44% of the frame width, from the user's 5 ft photos), each held for 6 s, with empty
frames between lamps. The app runs the shipped model, which was trained on these photos, so this checks the app's
crop/follow pipeline, not accuracy (accuracy: sim_twopass.py / sim_tiles.py with the cv models).
    ../switch/.venv/bin/python make_stand_video.py"""
import cv2, numpy as np
from labels2 import boxes2, path2
from candidates import load
from sim_height import shot
W, H, FPS = 1080, 1920, 5
SEQ = [('S12', 0.44), ('X20', 0.44), ('X46', 0.44), ('G0', 0.44), ('S15', 0.25), ('X26', 0.25)]
with open('data/scratch/stand.y4m', 'wb') as f:
    f.write(f'YUV4MPEG2 W{W} H{H} F{FPS}:1 Ip A1:1 C420jpeg\n'.encode())
    def put(bgr):
        f.write(b'FRAME\n'); f.write(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).tobytes())
    empty = np.full((H, W, 3), (200, 200, 200), np.uint8)
    for n, s in SEQ:
        fr = shot(load(path2(n)), boxes2(n), W, s, 'now', 7)
        for _ in range(FPS * 2): put(empty)
        for _ in range(FPS * 6): put(fr)
print('frames: per lamp 2 s empty + 6 s lamp:', ' '.join(f'{n}@{s:.0%}' for n, s in SEQ))
