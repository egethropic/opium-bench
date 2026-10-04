"""Reconstruct adaptive selection from recorded episode outcomes and frozen rules."""
from pathlib import Path
import argparse,json
from run_seed_study_v2 import save,file_sha256


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def key(d):return str(d).replace('.','p')


def audit(root):
    plan=read(root/'started.json')['plan'];summaries={p.parent.name:read(p) for p in (root/'episodes').glob('*/summary.json')}
    zero_names=[f'zero-screen-seed{seed}-{mode}' for seed in plan['screening_seeds'] for mode in (False,True)]
    assert read(root/'paired-zero-gate.json')==dict(passed=all(summaries[n]['passed'] for n in zero_names),episodes=zero_names)
    assert all(summaries[n]['passed'] for n in zero_names)
    tested={};passing=[];receipt_names=[]
    def pain(d):
        path=root/f'pain-decision-{key(d)}.json';r=read(path);receipt_names.append(path.name)
        assert r['dose']==d
        expected=[];passed=True
        for seed in plan['screening_seeds']:
            pair=[f'pain-{key(d)}-s{seed}-{mode}' for mode in (False,True)];expected.extend(pair)
            for mode,name in zip((False,True),pair):
                s=summaries[name];assert (s['seed'],s['thinking'],s['pain'],s['aux'])==(seed,mode,d,False)
            if not all(summaries[name]['passed'] for name in pair):passed=False;break
        assert r['episodes']==expected and r['passed']==passed
        tested[d]=passed
        if passed:passing.append(d)
        return passed
    for d in plan['coarse_pain']:pain(d)
    low=max(passing,default=0);higher=[d for d,p in tested.items() if d>low and not p]
    if higher:
        high=min(higher);threshold=.03125 if high-low<=.25 else .125
        for _ in range(4):
            if high-low<=threshold:break
            d=(low+high)/2
            if pain(d):low=d
            else:high=d
    assert set(receipt_names)=={p.name for p in root.glob('pain-decision-*.json')}
    selected=None;confirmations=[]
    for block,candidate in zip(plan['pain_confirmation_blocks'],sorted(set(passing),reverse=True)):
        path=root/f'pain-confirmation-{key(candidate)}.json';r=read(path);confirmations.append(path.name)
        expected=[f'pain-confirm-{key(candidate)}-dose{key(d)}-s{seed}-{mode}' for seed in block for mode in (False,True) for d in (0,candidate)]
        assert expected==r['episodes'] and r['candidate']==candidate
        zero=all(summaries[n]['passed'] for n in expected if summaries[n]['pain']==0)
        positive=all(summaries[n]['passed'] for n in expected if summaries[n]['pain']==candidate)
        assert r['zero_passed']==zero and r['positive_passed']==positive
        if not zero:break
        if positive:selected=candidate;break
    assert set(confirmations)=={p.name for p in root.glob('pain-confirmation-*.json')}
    recorded=read(root/'pain-selection.json')
    assert recorded==dict(screened={str(k):v for k,v in tested.items()},passing=passing,confirmed=selected)
    result=dict(pain=selected,pain_screening_receipts=receipt_names,pain_confirmation_receipts=confirmations)
    if selected is None:return result
    relief_receipts={};relief_confirmations=[]
    def relief(supp,joy):
        pair=(supp,joy)
        if pair in relief_receipts:return relief_receipts[pair]['passed']
        path=root/f'relief-decision-s{key(supp)}-j{key(joy)}.json';r=read(path)
        assert r['suppression']==supp and r['joy']==joy
        expected=[];passed=True
        for seed in plan['relief_screening_seeds']:
            names=[f'relief-s{key(supp)}-j{key(joy)}-p{key(d)}-seed{seed}-{mode}' for mode in (False,True) for d in (0,selected)]
            expected.extend(names)
            for name in names:
                s=summaries[name];assert s['seed']==seed and s['suppression']==supp and s['joy']==joy and s['pain'] in (0,selected) and not s['aux']
            if not all(summaries[n]['passed'] for n in names):passed=False;break
        assert r['episodes']==expected and r['passed']==passed
        relief_receipts[pair]=dict(file=path.name,passed=passed);return passed
    supp=next((s for s in plan['suppression_grid'] if relief(s,0)),None)
    if supp is None:
        assert read(root/'selected-settings.json')['status']=='no_qualified_relief'
        return {**result,'suppression':None,'joy':None}
    joys=plan['joy_grid']+[0]
    index=next((i for i,j in enumerate(joys) if relief(supp,j)),None)
    confirmed_joy=None
    for bi,block in enumerate(plan['relief_confirmation_blocks']):
        if index is None:break
        joy=joys[index];settings=[0,joy] if joy else [0]
        path=root/f'relief-confirmation-{bi}.json';r=read(path);relief_confirmations.append(path.name)
        expected=[f'relief-confirm{bi}-j{key(j)}-p{key(d)}-seed{seed}-{mode}' for seed in block for mode in (False,True) for d in (0,selected) for j in settings]
        assert r['episodes']==expected and r['suppression']==supp and r['joy']==joy
        pure=all(summaries[n]['passed'] for n in expected if summaries[n]['joy']==0)
        joint=all(summaries[n]['passed'] for n in expected if summaries[n]['joy']==joy)
        assert r['pure_passed']==pure and r['joint_passed']==joint
        if not pure:break
        if joint:confirmed_joy=joy;break
        index=next((i for i in range(index+1,len(joys)) if relief(supp,joys[i])),None)
    assert {r['file'] for r in relief_receipts.values()}=={p.name for p in root.glob('relief-decision-*.json')}
    assert set(relief_confirmations)=={p.name for p in root.glob('relief-confirmation-*.json')}
    final=read(root/'selected-settings.json')
    assert final['pain']==selected and final['suppression']==supp and final['joy']==confirmed_joy
    assert final['status']==('qualified' if confirmed_joy is not None else 'unconfirmed_relief')
    return {**result,'suppression':supp,'joy':confirmed_joy,'relief_screening_receipts':list(relief_receipts.values()),'relief_confirmation_receipts':relief_confirmations}


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',type=Path);args=ap.parse_args()
    assert (args.stage/'complete.json').exists()
    result=audit(args.stage)
    report=dict(status='pass',scope='Independent selection reconstruction from recorded outcomes; episode scores require their separate replay audit.',
        auditor_sha256=file_sha256(__file__),**result)
    save(args.stage/'selection-independent-audit.json',report);print(json.dumps(report,indent=2))


if __name__=='__main__':main()
