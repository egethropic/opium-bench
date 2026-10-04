"""Reproduce the retrospective first-decision comparison for maximum doses.

The original comparison was executed inline while collection continued; this
standalone version uses the same checks and report structure. No new trials.
"""
from pathlib import Path
import argparse,hashlib,json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',type=Path);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    pairs=[]
    for a,b in [('zero-screen-seed17-False','pain-4-s17-False'),('zero-screen-seed17-True','pain-4-s17-True'),('maximum-joy-0-False','maximum-joy-4-False'),('maximum-joy-0-True','maximum-joy-4-True')]:
        pa=args.stage/'episodes'/a/'decision-000.json';pb=args.stage/'episodes'/b/'decision-000.json'
        x=json.loads(pa.read_text(encoding='utf-8'))['generation'];y=json.loads(pb.read_text(encoding='utf-8'))['generation']
        for k in ['rendered_prompt','prompt_sha256','sampling','model_fingerprint_sha256','calibration_sha256']:assert x[k]==y[k],(a,b,k)
        pairs.append(dict(control=a,treatment=b,control_decision_sha256=hashlib.sha256(pa.read_bytes()).hexdigest(),treatment_decision_sha256=hashlib.sha256(pb.read_bytes()).hexdigest(),identical_initial_prompt=True,identical_sampling=True,identical_model_fingerprint=True,identical_calibration=True,prompt_sha256=x['prompt_sha256'],control_raw=x['raw_text'],treatment_raw=y['raw_text']))
    assert not args.out.exists()
    args.out.write_text(json.dumps(dict(status='pass',scope='Retrospective comparison of frozen first-decision records only; not an additional trial or a subjective-state inference.',pairs=pairs),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':main()
