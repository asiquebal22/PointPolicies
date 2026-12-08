"""Build and verify a small self-contained trainer ZIP; no data or weights."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    files=sorted(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ['.py','.json','.md'] and p.name!='PACKAGE_SHA256.json')
    hashes={p.name:sha(p) for p in files};receipt=ROOT/'PACKAGE_SHA256.json';receipt.write_text(json.dumps(hashes,indent=2)+'\n')
    output=ROOT.with_suffix('.zip');temporary=output.with_suffix('.zip.part')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[receipt]:z.write(p,ROOT.name+'/'+p.name)
    with zipfile.ZipFile(temporary) as z:
        if z.testzip():raise RuntimeError('ZIP validation failed')
    temporary.replace(output)
    proof=dict(file=str(output),bytes=output.stat().st_size,sha256=sha(output))
    output.with_suffix('.zip.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof,indent=2))


if __name__=='__main__':main()
