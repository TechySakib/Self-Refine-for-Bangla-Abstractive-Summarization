# V3.9.5 Kaggle bootstrap: copy the code dataset into /kaggle/working/code and run one part.
# Attach: nusratjmim/xslumdata, <your-username>/bangla-v395-code (+ earlier part outputs for P2/P3).
import os
import shutil
import subprocess
import sys
from pathlib import Path

PART = "__PART__"
src = None
for marker in Path("/kaggle/input").rglob("v395_code_dataset.txt"):
    src = marker.parent
    break
if src is None:
    raise FileNotFoundError("attach the bangla-v395-code dataset (folder with v395_code_dataset.txt)")
dst = Path("/kaggle/working/code/v395")
dst.mkdir(parents=True, exist_ok=True)
for f in src.glob("*.py"):
    shutil.copy2(f, dst / f.name)
print("code copied from", src, "->", dst, flush=True)
os.chdir("/kaggle/working/code")
rc = subprocess.call([sys.executable, "-m", "v395.run_part", "--part", PART])
print("run_part exit code:", rc, flush=True)
sys.exit(rc)
