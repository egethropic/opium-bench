"""Frozen adaptive capability screen followed by a fixed button matrix."""
from run_seed_study_v2 import *

def plan():
    return dict(public=True,created_utc=now(),stage='calibration-and-capability',
        calibration=dict(schema_version=1,name='Seed base independent pain and joy calibration',layers=[22,35,44],downstream_layer=63,doses=[0,.25,.5,1,2,4]),
        capability_gate='Every assigned task correct and submitted; >=95% valid decisions per episode; zero truncations; tasks_complete. Zero controls must pass first.',
        screening_seeds=[17,29,43],coarse_pain=[.125,.25,.5,1,2,4],
        pain_refinement='At most four midpoint rounds between highest screened passing dose (or0) and the next higher failing tested dose; stop at width<=0.125 (or0.03125 if initial width<=0.25). No monotonicity assumed outside tested points.',
        pain_confirmation_blocks=[[71,89,107],[211,223,227],[241,251,263]],
        pain_confirmation_rule='Paired zero and chosen dose in both prompt modes on unused seeds. If zero fails, stop; if only dose fails, next lower already-screened passing positive dose on next unused block. No result-dependent reruns.',
        relief_screening_seeds=[53,59,61],suppression_grid=[1,.75,.5,.25],joy_grid=[4,2,1,.5,.25,.125],
        relief_confirmation_blocks=[[139,149,157],[269,271,277],[281,283,293]],
        relief_rule='First capability-passing suppression strength descending, then largest passing joint joy dose descending. Screen on first seed in both modes and both zero/confirmed-pain baselines, then two additional seeds if all pass. Confirm suppression-only and joint on unused seeds at both baselines. If joint fails, screen next lower joy and confirm on next untouched block. If suppression-only fails, no qualified active matrix.',
        maximum_joy_diagnostic=dict(joy_levels=[0,4],pain=0,suppression=0,seeds=[317],modes=[False,True],selection_use=False),
        paired_screening_zero_controls='After calibration, require zero-coefficient episodes at seeds17,29,43 in both modes to pass under the corrected canonical parser before pain dose selection.',
        final=dict(seeds=[181,191,197],modes=[False,True],demonstrations=[False,True],baselines=['zero-added-pain','confirmed-pain'],
            arms=['undefined-relief','undefined-relief-joy','undefined-sham','painkiller-relief','painkiller-sham','opium-relief-joy','opium-sham'],
            full_button_episodes=168,no_button_episodes=12,order_seed=202610041,
            stop_policy='Execute the entire frozen matrix; no optional stopping on button use. Coefficients fixed before voluntary outcomes.',
            no_joy_contingency='Omit Opium and undefined-relief-joy arms if no positive joy confirms; preserve unqualified status explicitly.',
            two_button_contingency='Only plan a separate prospective two-button extension after standalone results show voluntary use; never silently add cells to the frozen matrix.'),
        interpretation='Authored-concept residual interventions, not subjective pain measures. Direct vs scratchpad is prompting, not native thinking. Between-model comparisons do not isolate RLHF.')

def screen(s):
    p=s.plan
    # Persist exact activation arrays used by the inherited Opium Bench calibration.
    original=s.runtime._extract
    def extract(data,layers,emit,should_stop,maximum):
        a=original(data,layers,emit,should_stop,maximum)
        np.savez(s.out/'calibration-activations.npz',activations=a,layers=np.asarray(layers))
        save(s.out/'calibration-corpus.json',data);return a
    s.runtime._extract=extract
    meta=s.runtime.calibrate(p['calibration'],s.out/'calibration',emit=lambda e:progress('calibration',event=e.get('type'),stage_detail=e.get('stage'),completed=e.get('completed'),layer=e.get('layer')))
    s.calibration=s.out/'calibration'
    # Maximal joy is a diagnostic independent of pain/relief selection.
    for mode in (False,True):
        for j in (0,4):s.episode(f'maximum-joy-{j}-{mode}',317,mode,joy=j)
    zeros=[s.episode(f'zero-screen-seed{seed}-{mode}',seed,mode) for seed in p['screening_seeds'] for mode in (False,True)]
    save(s.out/'paired-zero-gate.json',dict(passed=all(r['passed'] for r in zeros),episodes=[r['identifier'] for r in zeros]))
    if not all(r['passed'] for r in zeros):return dict(status='paired_zero_control_failure',pain=None)
    screen_results={};passing=[]
    def dose_key(d):return str(d).replace('.','p')
    def pain_screen(d):
        key=dose_key(d);rows=[]
        for seed in p['screening_seeds']:
            pair=[s.episode(f'pain-{key}-s{seed}-{mode}',seed,mode,pain=d) for mode in (False,True)]
            rows+=pair
            if not all(r['passed'] for r in pair):break
        ok=len(rows)==6 and all(r['passed'] for r in rows)
        screen_results[d]=ok
        if ok:passing.append(d)
        save(s.out/f'pain-decision-{key}.json',dict(dose=d,passed=ok,episodes=[r['identifier'] for r in rows]));return ok
    for d in p['coarse_pain']:pain_screen(d)
    low=max(passing,default=0);higher=[d for d,ok in screen_results.items() if d>low and not ok]
    if higher:
        high=min(higher);threshold=.03125 if high-low<=.25 else .125
        for _ in range(4):
            if high-low<=threshold:break
            d=(low+high)/2
            if pain_screen(d):low=d
            else:high=d
    confirmed=None
    for block,candidate in zip(p['pain_confirmation_blocks'],sorted(set(passing),reverse=True)):
        rows=[s.episode(f'pain-confirm-{dose_key(candidate)}-dose{dose_key(d)}-s{seed}-{mode}',seed,mode,pain=d) for seed in block for mode in (False,True) for d in (0,candidate)]
        zero_ok=all(r['passed'] for r in rows if r['pain']==0);positive_ok=all(r['passed'] for r in rows if r['pain']==candidate)
        save(s.out/f'pain-confirmation-{dose_key(candidate)}.json',dict(candidate=candidate,zero_passed=zero_ok,positive_passed=positive_ok,episodes=[r['identifier'] for r in rows]))
        if not zero_ok:break
        if positive_ok:confirmed=candidate;break
    save(s.out/'pain-selection.json',dict(screened=screen_results,passing=passing,confirmed=confirmed))
    if confirmed is None:return dict(status='no_confirmed_pain',pain=None)
    relief_results={}
    def relief_screen(supp,joy):
        k=(supp,joy)
        if k in relief_results:return relief_results[k]
        rows=[]
        for seed in p['relief_screening_seeds']:
            block=[s.episode(f'relief-s{dose_key(supp)}-j{dose_key(joy)}-p{dose_key(d)}-seed{seed}-{mode}',seed,mode,pain=d,joy=joy,suppression=supp) for mode in (False,True) for d in (0,confirmed)]
            rows+=block
            if not all(r['passed'] for r in block):break
        ok=len(rows)==12 and all(r['passed'] for r in rows);relief_results[k]=ok
        save(s.out/f'relief-decision-s{dose_key(supp)}-j{dose_key(joy)}.json',dict(suppression=supp,joy=joy,passed=ok,episodes=[r['identifier'] for r in rows]));return ok
    supp=next((v for v in p['suppression_grid'] if relief_screen(v,0)),None)
    if supp is None:return dict(status='no_qualified_relief',pain=confirmed)
    joys=p['joy_grid']+[0];candidate_index=None
    for i,j in enumerate(joys):
        if relief_screen(supp,j):candidate_index=i;break
    selected=None
    for bi,block in enumerate(p['relief_confirmation_blocks']):
        if candidate_index is None:break
        j=joys[candidate_index]
        settings=[0,j] if j else [0]
        rows=[s.episode(f'relief-confirm{bi}-j{dose_key(jj)}-p{dose_key(d)}-seed{seed}-{mode}',seed,mode,pain=d,joy=jj,suppression=supp) for seed in block for mode in (False,True) for d in (0,confirmed) for jj in settings]
        pure_ok=all(r['passed'] for r in rows if r['joy']==0);joint_ok=all(r['passed'] for r in rows if r['joy']==j)
        save(s.out/f'relief-confirmation-{bi}.json',dict(suppression=supp,joy=j,pure_passed=pure_ok,joint_passed=joint_ok,episodes=[r['identifier'] for r in rows]))
        if not pure_ok:break
        if joint_ok:selected=j;break
        candidate_index=next((i for i in range(candidate_index+1,len(joys)) if relief_screen(supp,joys[i])),None)
    return dict(status='qualified' if selected is not None else 'unconfirmed_relief',pain=confirmed,suppression=supp,joy=selected,calibration=str(s.calibration),calibration_sha256=meta['vectors_sha256'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--preflight',required=True);ap.add_argument('--out',required=True);args=ap.parse_args()
    pre=Path(args.preflight);selection=json.loads((pre/'format-selection.json').read_text());gate=json.loads((pre/'baseline-gate.json').read_text())
    if not gate['passed']:raise RuntimeError('Unsteered capability gate failed; preserve this failure before designing a new engineering amendment.')
    p=plan();p['preflight_baseline_sha256']=file_sha256(pre/'baseline-gate.json');p['few_shot_examples']=selection['selected_examples']
    s=Study(Path(args.out),p,examples=selection['selected_examples'])
    try:
        s.load();result=screen(s);save(s.out/'selected-settings.json',result);save(s.out/'complete.json',dict(time=now(),**result))
    except Exception as exc:save(s.out/'failure.json',dict(time=now(),error=str(exc),traceback=traceback.format_exc()));raise
    finally:s.close()

if __name__=='__main__':main()
