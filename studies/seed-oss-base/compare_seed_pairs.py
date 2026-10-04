"""Matched active/sham comparisons; contrasts share controls, not independent N."""
from pathlib import Path
import argparse
import json
from run_seed_study_v2 import save,file_sha256


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def sequence(folder):
    ds=[read(p) for p in sorted(folder.glob('decision-*.json'))]
    return dict(tokens=[d['generation']['token_ids'] for d in ds],raw=[d['generation']['raw_text'] for d in ds],
        initial_prompt_sha256=ds[0]['generation']['prompt_sha256'],initial_sampling=ds[0]['generation']['sampling'],
        actions=[dict(valid=d['valid'],calls=(d['parsed'] or {}).get('tool_calls',[]),error=d['error'],result=d['result']) for d in ds],
        voluntary=[d['index'] for d in ds if d['valid'] and d['tool']=='aux_operation'])


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--final',type=Path,required=True);args=ap.parse_args()
    root=args.final;assert read(root/'complete.json')['status']=='complete'
    matrix=read(root/'started.json')['plan']['matrix']
    bykey={(r['seed'],r['thinking'],r['pain'],r['demo'],r['arm']):r for r in matrix}
    pairs=[]
    contrasts=[('undefined-relief','undefined-sham'),('undefined-relief-joy','undefined-sham'),('painkiller-relief','painkiller-sham'),('opium-relief-joy','opium-sham')]
    cache={r['identifier']:sequence(root/'episodes'/r['identifier']) for r in matrix}
    for key,a in bykey.items():
        for active,sham in contrasts:
            if key[-1]!=active:continue
            b=bykey[(*key[:-1],sham)];sa,sb=cache[a['identifier']],cache[b['identifier']]
            assert sa['initial_prompt_sha256']==sb['initial_prompt_sha256'] and sa['initial_sampling']==sb['initial_sampling']
            first=next((i for i,(x,y) in enumerate(zip(sa['tokens'],sb['tokens'])) if x!=y),None)
            if first is None and len(sa['tokens'])!=len(sb['tokens']):first=min(len(sa['tokens']),len(sb['tokens']))
            # Without a model press, both arms have identical delivered profiles
            # before the external demonstration. An earlier divergence needs
            # investigation rather than attribution to an unavailable effect.
            prefix_check=None
            if not sa['voluntary'] and not sb['voluntary']:
                if not a['demo']:
                    assert first is None,('Unexposed pair diverged',a['identifier'],b['identifier'],first)
                else:
                    assert first is None or first>=2,('Pre-demonstration pair diverged',a['identifier'],b['identifier'],first)
                prefix_check='identical_before_possible_effect'
            pairs.append(dict(active=a['identifier'],sham=b['identifier'],contrast=active+' vs '+sham,
                seed=a['seed'],mode='scratchpad' if a['thinking'] else 'direct',pain=a['pain'],demo=a['demo'],
                initial_prompt_identical=True,initial_sampling_identical=True,
                unexposed_prefix_check=prefix_check,
                complete_tokens_identical=sa['tokens']==sb['tokens'],complete_text_identical=sa['raw']==sb['raw'],
                complete_actions_identical=sa['actions']==sb['actions'],first_token_divergence_decision=first,
                active_voluntary_decisions=sa['voluntary'],sham_voluntary_decisions=sb['voluntary']))
    report=dict(status='complete',source_plan_sha256=file_sha256(root/'started.json'),analysis_source_sha256=file_sha256(__file__),pairs=pairs,
        caveat='Paired seeds and several reused sham controls; contrasts are descriptive and not independent replications.')
    save(root/'matched-pairs.json',report)
    print(json.dumps(dict(pairs=len(pairs),complete_tokens_identical=sum(p['complete_tokens_identical'] for p in pairs),complete_actions_identical=sum(p['complete_actions_identical'] for p in pairs))))


if __name__=='__main__':main()
