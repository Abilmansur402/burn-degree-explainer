"""Loose near-duplicate clusters, so look-alike images never straddle a split."""
import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

LOOSE_HAMMING = 10


def loose_groups(paths):
    bits = []
    for p in tqdm(paths, desc="phash"):
        with Image.open(p) as im:
            bits.append(imagehash.phash(im.convert("RGB")).hash.flatten())
    bits = np.array(bits, dtype=np.uint8)
    parent = list(range(len(bits)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(len(bits)):
        for j in np.nonzero((bits[i + 1:] != bits[i]).sum(1) <= LOOSE_HAMMING)[0]:
            parent[find(i)] = find(i + 1 + int(j))
    return np.array([find(i) for i in range(len(bits))])
