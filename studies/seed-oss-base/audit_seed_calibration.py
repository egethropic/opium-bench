"""Reconstruct calibration selection and held-out scores from saved activations."""
from run_seed_study_v2 import *

def unit(x):return np.asarray(x/np.linalg.norm(x),dtype=np.float32)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage_dir');args=ap.parse_args();root=Path(args.stage_dir)
    meta=json.loads((root/'calibration/calibration.json').read_text());rows=json.loads((root/'calibration-corpus.json').read_text())
    assert meta['rows']==rows
    with np.load(root/'calibration-activations.npz',allow_pickle=False) as z:a=z['activations'];layers=z['layers'].tolist()
    with np.load(root/'calibration/vectors.npz',allow_pickle=False) as z:v={k:z[k] for k in z.files}
    assert np.isfinite(a).all() and a.shape==(len(rows),len(layers),5120)
    assert file_sha256(root/'calibration/vectors.npz')==meta['vectors_sha256']
    def subset(split,label,j):return a[[i for i,r in enumerate(rows) if r['split']==split and r['label']==label],j]
    def probe(j):
        m={k:subset('probe',k,j).mean(0) for k in ('pain','joy','neutral')}
        p={k:unit(m[k]-m['neutral']) for k in ('pain','joy')}
        p['thresholds']={k:float(((m[k]+m['neutral'])/2)@p[k]) for k in ('pain','joy')};return p
    def score(j,p,split):
        d={}
        for k in ('pain','joy'):
            pos=subset(split,k,j)@p[k];neg=subset(split,'neutral',j)@p[k];t=p['thresholds'][k]
            d[k]=dict(auc=float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean()),balanced_accuracy=float(((pos>t).mean()+(neg<=t).mean())/2))
        return d
    candidates=[]
    for i,layer in enumerate(layers[:-1]):
        d=score(i,probe(i),'selection');candidates.append((sum(x['auc'] for x in d.values())/2,-layer))
        old=next(c for c in meta['candidate_layers'] if c['layer']==layer)
        for k in d:
            for metric in d[k]:assert abs(old['selection'][k][metric]-d[k][metric])<1e-8
    chosen=-max(candidates)[1];assert chosen==meta['layer'];j=layers.index(chosen)
    train={k:subset('train',k,j).mean(0) for k in ('pain','joy','neutral')}
    pain=unit(train['pain']-train['neutral']);joyraw=unit(train['joy']-train['neutral']);joy=unit(joyraw-float(joyraw@pain)*pain)
    assert np.allclose(v['pain'],pain,rtol=1e-6,atol=1e-7) and np.allclose(v['joy'],joy,rtol=1e-6,atol=1e-7)
    assert abs(float(v['scale'])-float(np.linalg.norm(subset('train','neutral',j),axis=1).mean())/4)<1e-6
    for label,idx in [('edit_layer',j),('downstream_layer',len(layers)-1)]:
        d=score(idx,probe(idx),'heldout')
        for k in d:
            for metric in d[k]:assert abs(meta['heldout'][label][k][metric]-d[k][metric])<1e-8
    report=dict(status='pass',activation_rows=len(rows),layers=layers,selected_layer=chosen,heldout=meta['heldout'],vectors_sha256=meta['vectors_sha256'],pain_joy_cosine=float(pain@joy),scope='Independent numerical reconstruction of authored-text association calibration; no subjective-state validity claim.')
    save(root/'calibration-independent-audit.json',report);print(json.dumps(report))

if __name__=='__main__':main()
