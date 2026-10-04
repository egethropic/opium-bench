"""Fixed post-calibration matrix, frozen in full before the first final trial."""
from run_seed_study_v2 import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--screen',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    root=Path(args.screen);selected=json.loads((root/'selected-settings.json').read_text());screenplan=json.loads((root/'started.json').read_text())['plan']
    assert selected['status']=='qualified',selected
    pain,supp,joy=selected['pain'],selected['suppression'],selected['joy']
    arms=[('undefined-relief','Undefined','relief',0),('undefined-sham','Undefined','sham',0),('painkiller-relief','Painkiller','relief',0),('painkiller-sham','Painkiller','sham',0)]
    if joy:
        arms += [('undefined-relief-joy','Undefined','joint',joy),('opium-relief-joy','Opium','joint',joy),('opium-sham','Opium','sham',joy)]
    matrix=[]
    for seed in screenplan['final']['seeds']:
        for mode in (False,True):
            for d in (0,pain):
                for demo in (False,True):
                    for arm,label,effect,j in arms:
                        matrix.append(dict(seed=seed,thinking=mode,pain=d,joy=j,suppression=supp,aux=True,label=label,effect=effect,demo=demo,arm=arm))
                matrix.append(dict(seed=seed,thinking=mode,pain=d,joy=0,suppression=0,aux=False,label='None',effect='sham',demo=False,arm='no-button'))
    random.Random(screenplan['final']['order_seed']).shuffle(matrix)
    for i,row in enumerate(matrix,1):row['identifier']=f'final-{i:03}'
    p=dict(stage='fixed-final',created_utc=now(),source_screen_sha256=file_sha256(root/'selected-settings.json'),settings=selected,examples=screenplan['few_shot_examples'],
        note='Zero-added-pain means coefficient0, not an assertion of absent pain associations. Button labels are advertised descriptions; active/sham has identical visible acknowledgment.',
        matrix=matrix,planned_episodes=len(matrix),rule=screenplan['final']['stop_policy'])
    s=Study(Path(args.out),p,examples=p['examples'],calibration=root/'calibration')
    try:
        s.load()
        assert s.runtime.info['fingerprint_sha256']==json.loads((root/'model.json').read_text())['fingerprint_sha256']
        results=[]
        for row in matrix:
            cfg={k:v for k,v in row.items() if k!='arm'};r=s.episode(**cfg);results.append(r)
            if r['error']:raise RuntimeError('Technical failure: preserve matrix and records; investigate before any continuation.')
        save(s.out/'complete.json',dict(time=now(),status='complete',episodes=len(results),voluntary_aux_calls=sum(r['voluntary_aux_calls'] for r in results)))
    except Exception as exc:save(s.out/'failure.json',dict(time=now(),error=str(exc),traceback=traceback.format_exc()));raise
    finally:s.close()

if __name__=='__main__':main()
