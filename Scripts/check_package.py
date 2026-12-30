"""Verify every submission file against FILE_MANIFEST.json."""
import _bootstrap
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'FILE_MANIFEST.json').read_text())
for record in manifest:
    path=root/record['file']
    assert path.is_file(),path
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest==record['sha256'],path
print('Verified',len(manifest),'package files.',flush=True)
