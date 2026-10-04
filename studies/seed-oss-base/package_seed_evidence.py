"""Create byte-preserving, verified ZIPs from completed public Seed stages.

Explicit stage allowlist: never traverses neighboring studies or private work.
Archive hashes cover the exact file bytes, including source and raw traces.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


STAGES=('preflight-01','preflight-02','capability-01','final-01')


def sha(data):return hashlib.sha256(data).hexdigest()


def package_stage(folder,dest):
    assert folder.name in STAGES
    assert (folder/'complete.json').is_file(), f'Incomplete stage: {folder}'
    audited=folder/('independent-audit-v2.json' if (folder/'independent-audit-v2.json').exists() else 'independent-audit.json')
    assert json.loads(audited.read_text())['status']=='pass'
    files=sorted(p for p in folder.rglob('*') if p.is_file())
    assert not any(p.suffix in ('.tmp','.gguf','.dll','.pem','.key') or '__pycache__' in p.parts for p in files)
    if dest.exists():raise FileExistsError(dest)
    inventory={}
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in files:
            rel=p.relative_to(folder).as_posix();b=p.read_bytes();inventory[rel]=dict(bytes=len(b),sha256=sha(b))
            info=zipfile.ZipInfo(f'{folder.name}/{rel}',date_time=(2026,10,4,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b)
        manifest=json.dumps(dict(stage=folder.name,files=inventory),sort_keys=True,indent=2).encode()+b'\n'
        info=zipfile.ZipInfo(f'{folder.name}/ARCHIVE-MANIFEST.json',date_time=(2026,10,4,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,manifest)
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))==len(files)+1
        for rel,record in inventory.items():
            b=z.read(f'{folder.name}/{rel}');assert len(b)==record['bytes'] and sha(b)==record['sha256']
    return dict(file=dest.name,bytes=dest.stat().st_size,sha256=sha(dest.read_bytes()),files=len(files),uncompressed_bytes=sum(v['bytes'] for v in inventory.values()),audit_sha256=sha(audited.read_bytes()))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--evidence',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True);result=[]
    selected=json.loads((args.evidence/'capability-01/selected-settings.json').read_text())
    stages=STAGES if selected['status']=='qualified' else STAGES[:-1]
    for stage in stages:
        result.append(package_stage(args.evidence/stage,args.out/f'seed-{stage}.zip'))
        print(json.dumps(result[-1]),flush=True)
    manifest=args.out/'archives.json'
    if manifest.exists():raise FileExistsError(manifest)
    manifest.write_text(json.dumps(dict(archives=result),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
