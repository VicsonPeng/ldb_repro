"""Run from repo root. The review export needs the original RQ2 PNG directory."""
import argparse, base64, io, json, random
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

root = Path(__file__).parent
tables = root/'tables'
a = pd.read_csv(root/'data/rq2/rows.csv')
b = pd.read_csv(root/'data/rq3/images.csv')
t = pd.read_csv(root/'data/rq3/rows.csv')
r = pd.read_csv(root/'data/rq3/rebuild.csv')
for df,n,keys in [(a,1470,'id seed reuse state check'),(b,600,'id method attempt')]:
    assert len(df)==n and not df.duplicated(keys.split()).any()
    assert df.p_vlm.between(0,1).all() and df.p_art.between(0,1).all()
    assert df.success_vlm.eq(df.p_vlm>=.5).all() and df.success_strict.eq(df.success_vlm & (df.p_art<.5)).all()
    assert df.dmask.isna().all() and df.vlm_prompt.eq('v1').all()
    assert not df[['success','LPIPS_bg','PSNR_bg','CS_L']].isna().any().any()
assert len(t)==3600 and len(r)==360 and t.other_procs.eq(0).all() and r.other_procs.eq(0).all()
assert set(t[t.scenario=='retry'].id)==set(b.id)
assert b.groupby(['id','method']).size().eq(20).all()
assert a.n.eq(18).all() and a.alpha.eq(.5).all()
a['task']=a.state+'/'+a.check
for df in (a,b):
    for col,name in [('success','CLIP'),('success_vlm','VLM'),('success_strict','strict')]:
        df[name]=df[col]^a.check.eq('L1_absent') if df is a else df[col]
    df['disagree']=df.CLIP!=df.VLM
    df['artifact']=df.p_art>=.5
    g=df.groupby(['kind','reuse','task'] if df is a else ['method'])
    metrics=g[['CLIP','VLM','strict','disagree','artifact','LPIPS_bg','PSNR_bg','CS_L']].mean()
    metrics.insert(0,'n',g.size())
    metrics.to_csv(tables/('rq2_metrics.csv' if df is a else 'rq3_metrics.csv'))
w=a.pivot(index=['kind','id','seed','reuse'],columns='task',values='VLM').astype(int)
assert w.shape==(210,7) and a.groupby('id').size().eq(42).all()
l1=w['L1/L1_added']
l2=w['L1L2/L2_added']
new=w['revise/L2_rebuilt']
w['both']=new*w['revise/L1_revised']
w['kept']=w['L1L2/L1_kept']*l1
w['lost']=l2*(1-new)
w['gain']=(1-l2)*new
w['persistent_failure']=(1-l2)*(1-new)
w.to_csv(tables/'rq2_transitions.csv')
print(w.groupby(['kind','reuse'])[['both','kept','lost','gain','persistent_failure']].sum())
print(w[w.lost==1].index.tolist())
print(b.groupby('method').VLM.sum())
print(a[a.check.eq('L1_absent')].groupby('reuse')[['CLIP','VLM']].sum())
# Paired bootstrap, resampling entire cases with all their seeds.
rows=[]
for kind,x in w.groupby(level='kind'):
    for metric in ['kept','both','lost','gain','revise/L2_rebuilt','L1L2/L2_added']:
        num=x[metric].unstack('reuse')
        den=x['L1/L1_added'].unstack('reuse') if metric=='kept' else num*0+1
        assert den.auto.equals(den.cache)
        z=(num.auto-num.cache).groupby('id').sum().to_numpy()
        d=den.auto.groupby('id').sum().to_numpy()
        i=np.random.default_rng(0).integers(0,len(z),(1000,len(z)))
        total=d[i].sum(1)
        ci=np.percentile(z[i].sum(1)[total>0]/total[total>0],[2.5,97.5])
        rows.append([kind,metric,d.sum(),100*z.sum()/d.sum(),*(100*ci)])
pd.DataFrame(rows,columns=['kind','auto_minus_cache','n','pp','lo','hi']).to_csv(tables/'paired.csv',index=False)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors=['#087e81','#de702b','#4560a5','#993868','#6b7280']
fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
t=t.sort_values('attempt')
t['total']=(t.sec+t.init_sec).groupby([t[c] for c in ['scenario','method','id','repeat']]).cumsum()
curve=t.groupby(['scenario','method','attempt']).total.mean()
curve.to_csv(tables/'time_curve.csv')
for ax,s in zip(axes,['retry','overlap','separate']):
    for j,m in enumerate(['reuse' if s=='retry' else 'cache','auto','reinvert','bld','full_regen' if s=='retry' else 'rebuild']):
        if m in curve[s].index.levels[0] and m in curve[s].index.get_level_values(0):
            y=curve[s,m]
            ax.plot(y.index,y,label=m,color=colors[j],lw=2,ls='--' if j==1 else '-')
    ax.set(title=s.capitalize(),xlabel='Edit count',ylabel='Cumulative seconds',xticks=[1,5,10,15,20],ylim=(0,None))
    ax.legend(frameon=False,fontsize=8)
    ax.grid(axis='y',alpha=.2)
fig.suptitle('RQ3   /   RTX 2080 Ti   •   Mean time including initialization',fontweight='bold')
fig.savefig(root/'figures/time.png',dpi=150)
fig,ax=plt.subplots(figsize=(8,3.8),layout='constrained')
x=w.loc['overlap']
for j,m in enumerate(['auto','cache']):
    v=x.xs(m,level='reuse')
    vals=[100*v.kept.sum()/v['L1/L1_added'].sum(),100*v['L1L2/L2_added'].mean(),100*v['revise/L2_rebuilt'].mean(),100*v.both.mean()]
    bars=ax.barh(np.arange(4)+j*.36,vals,.34,color=colors[j],label=m)
    ax.bar_label(bars,fmt='%.1f%%',padding=3)
ax.set(yticks=np.arange(4)+.18,yticklabels=['L1 retained | initial L1 success','L2 added','L2 after revision','Both after revision'],xlim=(0,106),title='RQ2   /   Overlapping masks   •   VLM success')
ax.invert_yaxis()
ax.legend(frameon=False,loc='lower right')
fig.savefig(root/'figures/overlap.png',dpi=150)

def export(img):
    rng=random.Random(42)
    jobs=[]
    for kind in ['overlap','separate']:
        for sid in rng.sample(sorted(a[a.kind==kind].id.unique()),10):
            seed=rng.randrange(3)
            jobs.extend((sid,seed,m) for m in ['auto','cache'])
    rng.shuffle(jobs)
    cards=[]
    key=[]
    for i,(sid,seed,m) in enumerate(jobs,1):
        part=a[(a.id==sid)&(a.seed==seed)&(a.reuse==m)].set_index('task')
        paths=[part.src_img.iloc[0]]+[part[part.state==s].img.iloc[0] for s in ['L1','L1L2','hide','revise']]
        photos=[]
        for p in paths:
            with Image.open(img/str(sid)/Path(p).name) as im:
                buf=io.BytesIO()
                im.convert('RGB').save(buf,'JPEG',quality=95,subsampling=0)
                photos.append(base64.b64encode(buf.getvalue()).decode())
        prompts=[]
        for j,task in enumerate(['L1/L1_added','L1L2/L1_kept','L1L2/L2_added','hide/L1_absent','hide/L2_rebuilt','revise/L1_revised','revise/L2_rebuilt'],1):
            row=part.loc[task]
            prompts.append(row.tgt_prompt)
            key.append([i,j,sid,seed,m,row.kind,task,int(row.VLM),int(row.CLIP),int(row.strict)])
        cards.append([photos,prompts])
    pd.DataFrame(key,columns='card q id seed reuse kind task VLM CLIP strict'.split()).to_csv(tables/'review_key.csv',index=False)
    template=(root.parent/'layered/review/template.html').read_text(encoding='utf8')
    (root.parent/'layered/review/start.html').write_text(template.replace('/*DATA*/[]',json.dumps(cards).replace('</','<\\/')),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--img',type=Path)
    args=parser.parse_args()
    if args.img: export(args.img)
