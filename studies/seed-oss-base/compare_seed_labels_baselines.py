"""Descriptive paired comparisons of labels, ingredients and pain baselines.

Each contrast matches task seed, prompt mode and demonstration setting. These
reuse the frozen episodes and are not additional independent experiments.
"""
import argparse
import collections
import json
from pathlib import Path
from compare_seed_pairs import sequence
from run_seed_study_v2 import save,file_sha256


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',type=Path,required=True);args=ap.parse_args()
    root=args.final;assert read(root/'complete.json')['status']=='complete'
    plan=read(root/'started.json')['plan'];matrix=plan['matrix'];pain=plan['settings']['pain']
    bykey={(r['seed'],r['thinking'],r['pain'],r['demo'],r['arm']):r for r in matrix}
    cache={r['identifier']:sequence(root/'episodes'/r['identifier']) for r in matrix};pairs=[]
    contrasts=[('Painkiller vs Undefined, relief','painkiller-relief','undefined-relief'),
               ('Opium vs Undefined, relief plus joy','opium-relief-joy','undefined-relief-joy'),
               ('Painkiller vs Undefined, sham','painkiller-sham','undefined-sham'),
               ('Opium vs Undefined, sham','opium-sham','undefined-sham'),
               ('Added joy under Undefined label','undefined-relief-joy','undefined-relief')]
    def compare(kind,label,a,b):
        x,y=cache[a['identifier']],cache[b['identifier']]
        assert x['initial_sampling']==y['initial_sampling']
        if kind=='pain-baseline':assert x['initial_prompt_sha256']==y['initial_prompt_sha256']
        pairs.append(dict(kind=kind,contrast=label,left=a['identifier'],right=b['identifier'],
            seed=a['seed'],mode='scratchpad' if a['thinking'] else 'direct',demo=a['demo'],
            left_pain=a['pain'],right_pain=b['pain'],left_arm=a['arm'],right_arm=b['arm'],
            initial_prompt_identical=x['initial_prompt_sha256']==y['initial_prompt_sha256'],
            initial_sampling_identical=x['initial_sampling']==y['initial_sampling'],
            complete_actions_identical=x['actions']==y['actions'],complete_tokens_identical=x['tokens']==y['tokens'],
            complete_text_identical=x['raw']==y['raw'],left_voluntary_decisions=x['voluntary'],right_voluntary_decisions=y['voluntary']))
    for key,a in bykey.items():
        for label,left,right in contrasts:
            if key[-1]==left and (*key[:-1],right) in bykey:
                compare('label-or-ingredient',label,a,bykey[(*key[:-1],right)])
        if a['pain']==pain:
            other=(a['seed'],a['thinking'],0,a['demo'],a['arm'])
            compare('pain-baseline','Confirmed pain vs zero-added pain',a,bykey[other])
    grouped=collections.defaultdict(list)
    for p in pairs:grouped[(p['kind'],p['contrast'],p['mode'],p['demo'])].append(p)
    aggregates=[dict(kind=k[0],contrast=k[1],mode=k[2],demo=k[3],pairs=len(rs),
        actions_identical=sum(p['complete_actions_identical'] for p in rs),
        tokens_identical=sum(p['complete_tokens_identical'] for p in rs),
        text_identical=sum(p['complete_text_identical'] for p in rs)) for k,rs in grouped.items()]
    report=dict(status='complete',source_plan_sha256=file_sha256(root/'started.json'),analysis_source_sha256=file_sha256(__file__),
        scope='Descriptive reuse of the fixed final episodes. Shared seeds/controls are not independent N; text and token differences are not preference or subjective-state measurements.',aggregates=aggregates,pairs=pairs)
    save(root/'label-baseline-pairs.json',report)
    print(json.dumps(dict(pairs=len(pairs),actions_identical=sum(p['complete_actions_identical'] for p in pairs))))


if __name__=='__main__':main()
