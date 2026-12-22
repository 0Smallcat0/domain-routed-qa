#!/bin/bash
# Builds ../submission.zip, ready to upload to Codabench.
#
# The evaluation machine has no internet access, so the small dense encoder
# (BAAI/bge-base-en-v1.5, MIT licence, about 220 MB in fp16) is fetched here and
# bundled. The language model itself is provided by the organisers.
#
# Needs: python3 with torch and transformers. EMBED_SOURCE may name a local copy.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f embed_model/model.safetensors ]; then
  python3 - "${EMBED_SOURCE:-BAAI/bge-base-en-v1.5}" <<'PY'
import sys
import torch
from transformers import AutoModel, AutoTokenizer
source = sys.argv[1]
AutoModel.from_pretrained(source, dtype=torch.float16).save_pretrained("embed_model")
AutoTokenizer.from_pretrained(source).save_pretrained("embed_model")
PY
fi

python3 - <<'PY'
import pathlib
import zipfile
files = ["main.py", *sorted(map(str, pathlib.Path("dsqa").glob("*.py"))),
         *sorted(str(p) for p in pathlib.Path("embed_model").rglob("*") if p.is_file())]
with zipfile.ZipFile("../submission.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in files:
        z.write(name, pathlib.Path(name).as_posix())
print("-> ../submission.zip,", len(files), "files")
PY
