"""prep_p4seq.py - KITTI tracking LiDAR sequences -> data/p4_seq.npz (forecasting jobs). CPU.

    python p4/prep_p4seq.py [--stride 5]
Every 5th scan (0.5 s). occ: occupied cells 64 x 64 x 8 (0.8 x 0.8 x 0.5 m; x 0..51.2, y -25.6..25.6, z -3..1 m), bit-packed.
rng: range image 32 x 256 of the front view, range in units of 0.25 m (0 = no return), uint8. ego: distance driven (m) and yaw change (rad) since the previous
kept scan, from the OXTS record. seq: sequence number. Sequences 0-15 train, 16-20 val.
"""
import argparse
import sys

import numpy as np

from p4common import DATA, DS, make_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stride", type=int, default=5)
    a = ap.parse_args()
    run = make_run("prep_p4seq", "PREP", "prep", 180)
    root = DS / "KITTI_tracking" / "training"
    dirs = sorted(p for p in (root / "velodyne").iterdir() if p.is_dir())
    if len(dirs) < 18:
        sys.exit(f"STOP: only {len(dirs)} sequences under the velodyne folder")
    O, R, E, S = [], [], [], []
    for d in dirs:
        ox = np.loadtxt(root / "oxts" / f"{d.name}.txt", ndmin=2)
        for f in sorted(d.glob("*.bin"))[::a.stride]:
            t = int(f.stem)
            p = np.fromfile(f, np.float32).reshape(-1, 4)[:, :3]
            k = np.floor((p - [0, -25.6, -3]) / [0.8, 0.8, 0.5]).astype(int)
            ok = ((k >= 0) & (k < [64, 64, 8])).all(1)
            o = np.zeros((64, 64, 8), bool)
            o[tuple(k[ok].T)] = True
            r = np.linalg.norm(p, axis=1)
            q = r > 1
            p, r = p[q], r[q]
            i = np.floor((0.05 - np.arcsin(p[:, 2] / r)) / 0.47 * 32).astype(int)
            j = np.floor((np.arctan2(p[:, 1], p[:, 0]) + 0.785) / 1.57 * 256).astype(int)
            q = (i >= 0) & (i < 32) & (j >= 0) & (j < 256) & (p[:, 0] > 0)
            m = np.full((32, 256), 1e3)
            np.minimum.at(m, (i[q], j[q]), r[q])
            O.append(np.packbits(o))
            R.append(np.where(m < 63, np.round(m * 4), 0).astype(np.uint8))
            w = ox[max(0, t - a.stride + 1):t + 1]
            E.append([w[:, 8].sum() * 0.1, w[:, 22].sum() * 0.1] if len(w) and t else [0, 0])
            S.append(int(d.name))
    out = dict(occ=np.stack(O), rng=np.stack(R), ego=np.array(E, np.float32), seq=np.array(S))
    np.savez(DATA / "p4_seq.npz", **out)
    run.finish("pass", "written", "scans", len(S), notes=f"{len(dirs)} sequences; mean occupied cells {np.unpackbits(out['occ'][::10], axis=1).sum(1).mean():.0f}")
    print("PREP_P4SEQ: OK", len(S), "scans")


if __name__ == "__main__":
    main()
