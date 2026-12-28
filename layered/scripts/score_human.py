"""python layered/scripts/score_human.py human_labels.csv"""
from pathlib import Path
import argparse
import pandas as pd

def score(key, labels):
    x=key.merge(labels[['card','q','ok']],on=['card','q'],how='outer',validate='one_to_one')
    if len(x)!=280 or not x.ok.isin([0,1]).all():
        raise ValueError('Expected all 280 answers (0 or 1), no missing or extra questions.')
    rows=[]
    def ratio(n,d):
        return n/d if d else float('nan')
    for task,d in [('all',x),*x.groupby('task')]:
        h=d.ok.astype(bool)
        for judge in ['VLM','CLIP','strict']:
            p=d[judge].astype(bool)
            tp,fp,fn,tn=[int(v.sum()) for v in [p&h,p&~h,~p&h,~p&~h]]
            acc=(h==p).mean()
            chance=h.mean()*p.mean()+(1-h.mean())*(1-p.mean())
            rows.append(dict(task=task,judge=judge,n=len(h),human_rate=h.mean(),judge_rate=p.mean(),
                             agreement=acc,kappa=ratio(acc-chance,1-chance),precision=ratio(tp,tp+fp),
                             recall=ratio(tp,tp+fn),tp=tp,fp=fp,fn=fn,tn=tn))
    return pd.DataFrame(rows),x[x.ok!=x.VLM]

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('labels',type=Path)
    args=parser.parse_args()
    folder=Path(__file__).resolve().parents[2]/'reports_layered'/'tables'
    result,diff=score(pd.read_csv(folder/'review_key.csv'),pd.read_csv(args.labels))
    result.to_csv(folder/'human_agreement.csv',index=False)
    diff.to_csv(folder/'human_vlm_disagreements.csv',index=False)
    print(result.head(3).to_string(index=False))
