#!/bin/bash
# Source-domain datasets (body mass and joint noise) into dataset/{env}/{shift}/{quality}.hdf5.
# The target-domain data (D4RL) is downloaded by d4rl at the first run.
set -e
cd "$(dirname "$0")/.."
gdown 1QuE4mo7VTiD2igzNi6B6-RMplL6P8GpQ -O data.zip
python - <<'PY'
import os
import re
import shutil
import zipfile

with zipfile.ZipFile("data.zip") as z:
    for name in z.namelist():
        m = re.fullmatch(r"dataset/(Hopper|Halfcheetah|Walker2d)/(body_mass|joint_noise)/(?:body|joint)_(.+)\.hdf5", name)
        if m is None:
            continue
        env, shift, quality = m.group(1).lower(), m.group(2), m.group(3)
        quality = {"random_replay": "random"}.get(quality, quality)  # walker2d joint noise random
        if quality not in ("medium", "medium_expert", "random"):
            continue
        path = os.path.join("dataset", env, shift, f"{quality}.hdf5")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with z.open(name) as src, open(path, "wb") as dst:
            shutil.copyfileobj(src, dst)
        print(path)
PY
rm data.zip
