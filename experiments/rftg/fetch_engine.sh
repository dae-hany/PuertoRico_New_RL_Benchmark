#!/usr/bin/env bash
# Fetches the Race for the Galaxy engine (GPL-2) at the pinned commit into
# vendor/rftg and checks every file against upstream_manifest.json. The engine is
# not redistributed with this repository.
set -euo pipefail
cd "$(dirname "$0")"
COMMIT=$(python3 -c "import json; print(json.load(open('upstream_manifest.json'))['commit'])")
rm -rf vendor/rftg_src && git clone --quiet https://github.com/bnordli/rftg vendor/rftg_src
git -C vendor/rftg_src checkout --quiet "$COMMIT"
mkdir -p vendor/rftg/network
python3 - <<'PY'
import hashlib, json, shutil
m = json.load(open("upstream_manifest.json"))
for name, digest in m["upstream_sha256"].items():
    shutil.copyfile(f"vendor/rftg_src/src/{name}", f"vendor/rftg/{name}")
    got = hashlib.sha256(open(f"vendor/rftg/{name}", "rb").read()).hexdigest()
    assert got == digest, (name, got)
print("engine files verified:", len(m["upstream_sha256"]))
PY
