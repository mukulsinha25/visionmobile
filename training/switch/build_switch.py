"""Build the Switch-part anomaly detector (PatchCore style) from photos of GOOD parts only.

    .venv/bin/python build_switch.py [good_dir] [bad_dir]

Output (../../public/models/):
    switch-anomaly-320.onnx   input  image [1,3,320,320] float 0..1 (RGB, center square of the camera frame)
                              output map   [1,1,40,40]    distance of each patch to the nearest good patch
    switch-meta.json          threshold and calibration numbers used by the app

The ONNX graph contains the ResNet18 feature extractor AND the memory bank of good patches, so the browser runs one model.
Anything that does not look like the good photos scores high, which is how unseen defects are caught.
"""
import json, sys, glob, os, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from PIL import Image, ImageOps
from torchvision.transforms import v2

S = 320                      # model input size (center square of the frame is resized to this)
BANK = 4096                  # patches kept in the memory bank (greedy coreset)
AUGS = 10                    # augmented copies per good photo
SEED = 0
GOOD = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '../../Switch/Good_Switch')
BAD = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '../../Switch/Bad_Switch_Parts')
OUT = os.path.join(os.path.dirname(__file__), '../../public/models')
torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
torch.set_num_threads(os.cpu_count() or 4)


def center_square(im: Image.Image) -> Image.Image:
    w, h = im.size; s = min(w, h)
    return im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((S, S), Image.BILINEAR)


def unique(paths):
    """Drop copies (same photo saved twice, or a smaller WhatsApp copy): they would make held-out scores too low."""
    keep, seen = [], []
    for p in paths:
        g = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert('L').resize((96, 128)), float)
        if any(np.abs(g - q).mean() < 3 for q in seen): print('  skip copy', os.path.basename(p)); continue
        seen.append(g); keep.append(p)
    return keep


def load(path):
    return center_square(ImageOps.exif_transpose(Image.open(path)).convert('RGB'))


to_t = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
aug = v2.Compose([
    v2.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.85, 1.2), fill=0),
    v2.ColorJitter(brightness=0.25, contrast=0.2, saturation=0.1, hue=0.01),
])


class Extractor(nn.Module):
    """ResNet18 layer2 + layer3 features, locally averaged, at 1/8 resolution -> [N, 384, S/8, S/8]."""
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1).eval()
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)
        self.l2, self.l3 = r.layer2, r.layer3
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x - self.mean) / self.std
        f2 = self.l2(self.stem(x)); f3 = self.l3(f2)
        f2 = F.avg_pool2d(f2, 3, 1, 1); f3 = F.avg_pool2d(f3, 3, 1, 1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        return torch.cat([f2, f3], 1)


class Detector(nn.Module):
    def __init__(self, ext: Extractor, bank: torch.Tensor):
        super().__init__()
        self.ext = ext
        self.register_buffer('bank', bank)                       # [B, C]
        self.register_buffer('bank_sq', (bank ** 2).sum(1))      # [B]

    def forward(self, x):
        f = self.ext(x)                                          # [1, C, h, w]
        _, c, h, w = f.shape
        q = f.reshape(c, h * w).t()                              # [hw, C]
        d2 = (q ** 2).sum(1, keepdim=True) - 2 * q @ self.bank.t() + self.bank_sq
        return d2.min(1).values.clamp(min=0).sqrt().reshape(1, 1, h, w)


@torch.no_grad()
def feats(ext, imgs):
    out = []
    for i in range(0, len(imgs), 8):
        f = ext(torch.stack(imgs[i:i + 8]))
        out.append(f.permute(0, 2, 3, 1).reshape(-1, f.shape[1]))
    return torch.cat(out)


def coreset(x: torch.Tensor, n: int) -> torch.Tensor:
    """Greedy k-center subsampling in a random 128-d projection (keeps the spread of the normal patches)."""
    if len(x) <= n: return x
    proj = x @ (torch.randn(x.shape[1], 128) / 128 ** 0.5)
    sel = [random.randrange(len(x))]
    d = torch.cdist(proj, proj[sel[0]:sel[0] + 1]).squeeze(1)
    for _ in range(n - 1):
        i = int(d.argmax()); sel.append(i)
        d = torch.minimum(d, torch.cdist(proj, proj[i:i + 1]).squeeze(1))
    return x[sel]


def make_bank(ext, imgs):
    tensors = [to_t(im) for im in imgs]
    pool = list(tensors)
    for t in tensors:
        for _ in range(AUGS): pool.append(aug(t))
    return coreset(feats(ext, pool), BANK)


@torch.no_grad()
def score(ext, bank, im):
    det = Detector(ext, bank).eval()
    m = det(to_t(im).unsqueeze(0))
    return float(m.max()), m


def main():
    ext = Extractor().eval()
    paths = unique(sorted(glob.glob(os.path.join(GOOD, '*.jp*g')) + glob.glob(os.path.join(GOOD, '*.png'))))
    assert len(paths) >= 3, f'need good photos in {GOOD}'
    good = [load(p) for p in paths]
    print(f'{len(good)} good photos from {GOOD}')

    # Leave-one-out: how high do GOOD parts score against a bank built without them? This sets the threshold.
    loo = []
    for i in range(len(good)):
        bank = make_bank(ext, good[:i] + good[i + 1:])
        s, _ = score(ext, bank, good[i]); loo.append(s)
        print(f'  leave-out {os.path.basename(paths[i])}: {s:.3f}')
    loo = np.array(loo)
    thr = float(loo.max() * 1.15)
    print(f'good (held out) max {loo.max():.3f} mean {loo.mean():.3f} -> threshold {thr:.3f}')

    bank = make_bank(ext, good)
    # Sanity check with the bad photos. These were NOT taken in the fixture, so a high score is expected for the wrong reason.
    bad_scores = []
    for p in sorted(glob.glob(os.path.join(BAD, '*.jp*g'))):
        bad_scores.append(score(ext, bank, load(p))[0])
    if bad_scores:
        b = np.array(bad_scores)
        print(f'bad photos (not in fixture, indicative only): n={len(b)} min {b.min():.3f} median {np.median(b):.3f}; flagged {int((b > thr).sum())}/{len(b)}')

    os.makedirs(OUT, exist_ok=True)
    det = Detector(ext, bank).eval()
    dummy = torch.zeros(1, 3, S, S)
    onnx_path = os.path.join(OUT, f'switch-anomaly-{S}.onnx')
    torch.onnx.export(det, dummy, onnx_path, input_names=['image'], output_names=['map'], opset_version=17, dynamo=False)
    # The exported file must give the same numbers as PyTorch.
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    t = to_t(good[0]).unsqueeze(0)
    a = sess.run(None, {'image': t.numpy()})[0]; b = det(t).detach().numpy()
    print('onnx vs torch max abs diff', float(np.abs(a - b).max()), '· size', os.path.getsize(onnx_path))
    json.dump({'size': S, 'grid': S // 8, 'threshold': thr, 'looMax': float(loo.max()), 'looMean': float(loo.mean()),
               'goodPhotos': len(good), 'bank': int(len(bank))},
              open(os.path.join(OUT, 'switch-meta.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
