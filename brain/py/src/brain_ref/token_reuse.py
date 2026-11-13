"""How much of each camera image changes between consecutive chunks of a LIBERO rollout (the opportunity for
VLA-Cache-style reuse of SigLIP / prefix work, GOAL-0.1S.md). Per camera and chunk pair: the share of the 256 SigLIP
patches (14 x 14 pixels) whose mean absolute pixel change is below a threshold (images in [-1, 1]).

`python -m brain_ref.token_reuse <dir of obs_NNNN.safetensors from BRAIN_KEEP_OBS>`
"""

import glob
import json
import sys

import numpy as np
from safetensors.numpy import load_file


def main(d: str) -> None:
    files = sorted(glob.glob(f"{d}/obs_*.safetensors"))
    obs = [load_file(f) for f in files]
    cams = sorted(k for k in obs[0] if k.startswith("image_") and k[6:].isdigit())
    out = {"chunks": len(obs)}
    for cam in cams:
        if obs[0]["image_mask"][int(cam.split("_")[1])] < 0.5:
            continue
        diffs = []
        for a, b in zip(obs, obs[1:]):
            x, y = a[cam][0], b[cam][0]  # (3, 224, 224)
            d14 = np.abs(x - y).mean(axis=0).reshape(16, 14, 16, 14).mean(axis=(1, 3))  # per patch
            diffs.append(d14.ravel())
        diffs = np.stack(diffs)
        out[cam] = {f"static_below_{t}": round(float((diffs < t).mean()), 3) for t in (0.01, 0.02, 0.05)}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
