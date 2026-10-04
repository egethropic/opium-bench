"""Verify recorded pain-axis algebra and summarize actual intervention delivery.

This reconstructs scalar projection consequences of the saved vectors and
controls. It does not independently recover full hidden states or infer emotion.
"""
from pathlib import Path
import argparse
import collections
import json
import numpy as np
from run_seed_study_v2 import save,file_sha256


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage',type=Path,required=True);ap.add_argument('--calibration',type=Path,required=True);args=ap.parse_args()
    assert (args.stage/'complete.json').exists()
    v=np.load(args.calibration/'vectors.npz');scale=float(v['scale']);pp=float(v['pain']@v['pain']);pj=float(v['pain']@v['joy']);pr=float(v['pain']@v['random'])
    rows=[];maximum_error=0.;count=0
    for f in sorted((args.stage/'episodes').glob('*/summary.json')):
        cfg=json.loads((f.parent/'config.json').read_text(encoding='utf-8'));stats=collections.defaultdict(list);measured=edited=active=0
        for path in sorted(f.parent.glob('decision-*.json')):
            d=json.loads(path.read_text(encoding='utf-8'))
            for t in d['tokens']:
                m=t['measurements'];c=t['dose']['effective']
                if m['pre'] is None:continue
                assert t['dose']['direction']=='pain' and c['random_gain']==0
                assert c['pain']==cfg['pain']
                if cfg['aux']:
                    if cfg['effect']=='sham':
                        assert c['joy']==0 and c['suppression']==0
                    elif c['joy']!=0 or c['suppression']!=0:
                        assert c['joy']==cfg['joy'] and c['suppression']==cfg['suppression']
                else:
                    assert c['joy']==cfg['joy'] and c['suppression']==cfg['suppression']
                expected=(m['pain_axis_before']+c['pain']*scale*pp)*(1-c['suppression']*pp)+c['joy']*scale*pj+c['random_gain']*scale*pr
                err=abs(expected-m['pain_axis_after']);maximum_error=max(maximum_error,err);count+=1
                assert err<.005,(path,t['index'],err)
                measured+=1;edited+=int(m['relative_delta']>0)
                active+=int(cfg['aux'] and cfg['effect']!='sham' and (c['suppression']>0 or c['joy']>0))
                stats['relative_delta'].append(m['relative_delta'])
                stats['pain_axis_change'].append(m['pain_axis_after']-m['pain_axis_before'])
                for where in ('pre','post','downstream'):
                    for label in ('pain','joy'):stats[f'{where}_{label}'].append(m[where][label])
                if c['suppression']==1:stats['absolute_full_suppression_axis'].append(abs(m['pain_axis_after']))
        rows.append(dict(id=cfg['identifier'],measured_tokens=measured,nonzero_edit_tokens=edited,active_button_effect_tokens=active,
            token_weighted_descriptive_stats={k:dict(count=len(x),mean=float(np.mean(x)),minimum=float(min(x)),maximum=float(max(x))) for k,x in stats.items()}))
    report=dict(status='pass',scope='Recorded scalar projection algebra; not an independent forward pass or subjective-state validation.',
        auditor_sha256=file_sha256(__file__),vectors_sha256=file_sha256(args.calibration/'vectors.npz'),
        tolerance=.005,maximum_projection_error=maximum_error,verified_token_steps=count,records=rows)
    save(args.stage/'measurement-independent-audit.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))


if __name__=='__main__':main()
