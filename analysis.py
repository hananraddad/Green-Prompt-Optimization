import pandas as pd, numpy as np, json, itertools
from scipy import stats
d=pd.read_csv('../data/results_scored.csv',parse_dates=['timestamp'] if False else None)
STR=['Zero-shot','Few-shot','Chain-of-Thought','Role-Based']; TASK=['Sentiment Analysis','Question Answering','Summarization']; MOD=['qwen2.5:7b','llama3.1:8b']
IDLE_W=(0.000166+0.000332)*3.6e6/60   # idle CPU+RAM power from 60 s baseline (W)
d['cr']=(d.cpu_energy_kwh+d.ram_energy_kwh)*1e6
d['act']=d.cr-IDLE_W*d.latency_sec/3.6
d['tot']=d.energy_mwh
d['flagged']=d.flagged.astype(bool)
def agg(df):
    return df.groupby(['model','task','strategy','example_id']).agg(cr=('cr','mean'),act=('act','mean'),tot=('tot','mean'),q=('quality','mean'),q2=('quality_2','mean'),out=('output_tokens','mean'),inp=('prompt_tokens','mean'),lat=('latency_sec','mean')).reset_index()
P=agg(d)
def ci(x):
    x=np.asarray(x,float); n=len(x); m=x.mean(); h=stats.t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n); return m,h
def holm(p):
    p=np.array(p); o=np.argsort(p); m=len(p); adj=np.empty(m); run=0
    for k,i in enumerate(o): run=max(run,(m-k)*p[i]); adj[i]=min(1,run)
    return adj
def wil(a,b):
    d_=np.asarray(a)-np.asarray(b)
    return 1.0 if np.allclose(d_,0) else stats.wilcoxon(a,b,zero_method='wilcox',method='auto').pvalue
def cell_table(metric,df=P):
    rows=[];pairs=[]
    for m in MOD:
        for t in TASK:
            w=df[(df.model==m)&(df.task==t)].pivot(index='example_id',columns='strategy',values=metric)[STR]
            fr=stats.friedmanchisquare(*[w[s] for s in STR]); n=len(w); W=fr.statistic/(n*(len(STR)-1))
            pr=list(itertools.combinations(STR,2)); pv=[wil(w[a],w[b]) for a,b in pr]; adj=holm(pv)
            for (a,b),p,pa in zip(pr,pv,adj):
                pairs.append(dict(model=m,task=t,metric=metric,a=a,b=b,p=p,p_holm=pa,mean_a=w[a].mean(),mean_b=w[b].mean()))
            padj={(a,b):pa for (a,b),pa in zip(pr,adj)}
            for s in STR:
                mean,h=ci(w[s]); base=w['Zero-shot'].mean()
                sig=''
                if s!='Zero-shot':
                    k=('Zero-shot',s) if ('Zero-shot',s) in padj else (s,'Zero-shot'); sig=padj[k]
                rows.append(dict(model=m,task=t,strategy=s,mean=mean,ci=h,rel_vs_zero=(mean/base-1)*100 if base else np.nan,p_holm_vs_zero=sig,friedman_chi2=fr.statistic,friedman_p=fr.pvalue,kendall_W=W,n=n))
    return pd.DataFrame(rows),pd.DataFrame(pairs)
out={}
E_cr,pw_cr=cell_table('cr'); E_cr.to_csv('out/energy_cr.csv',index=False); pw_cr.to_csv('out/pairs_cr.csv',index=False)
E_act,_=cell_table('act'); E_tot,_=cell_table('tot')
Q,pw_q=cell_table('q'); Q.to_csv('out/quality.csv',index=False); pw_q.to_csv('out/pairs_q.csv',index=False)
Q2,_=cell_table('q2')
E_tot.to_csv('out/energy_total.csv',index=False); E_act.to_csv('out/energy_active.csv',index=False)
pd.set_option('display.width',250); pd.set_option('display.max_columns',30)
print('=== ENERGY CPU+RAM (mWh) ===');print(E_cr.round(3).to_string())
print('\n=== QUALITY ===');print(Q.round(3).to_string())
print('\nQA token-F1 means:');print(Q2[Q2.task=='Question Answering'][['model','strategy','mean','friedman_p']].round(3).to_string())
print('\nSignificant Holm pairs (energy CPU+RAM):',(pw_cr.p_holm<.05).sum(),'of',len(pw_cr));print(pw_cr[pw_cr.p_holm>=.05].round(4).to_string())
print('\nSignificant Holm pairs (quality):',(pw_q.p_holm<.05).sum(),'of',len(pw_q));print(pw_q[pw_q.p_holm<.05].round(4).to_string())
# efficiency: energy per correct answer
eff=E_cr[['model','task','strategy','mean']].merge(Q[['model','task','strategy','mean']],on=['model','task','strategy'],suffixes=('_e','_q'))
eff['mwh_per_correct']=eff.mean_e/eff.mean_q; eff=eff[eff.task!='Summarization']
print('\n=== energy per correct answer (mWh) ===');print(eff.round(1).to_string()); eff.to_csv('out/eff.csv',index=False)
# sensitivity
Pc=agg(d[~d.flagged]);Pc=Pc.groupby(['model','task','strategy']).filter(lambda g:len(g)>=5)
cm=P.groupby(['model','task','strategy']).cr.mean(); cmc=Pc.groupby(['model','task','strategy']).cr.mean()
dif=((cmc/cm-1)*100).abs(); print('\nclean vs all: mean |diff| %.2f%% max %.2f%% (n runs flagged %d)'%(dif.mean(),dif.max(),d.flagged.sum()))
ratio=lambda E:{(m,t):E[(E.model==m)&(E.task==t)].set_index('strategy')['mean'] for m in MOD for t in TASK}
print('\nCoT / Zero-shot ratio  [cr | active | total]')
for m in MOD:
    for t in TASK:
        r=[E[(E.model==m)&(E.task==t)].set_index('strategy')['mean'] for E in (E_cr,E_act,E_tot)]
        print(m[:5],t[:5],' '.join('%.2f'%(x['Chain-of-Thought']/x['Zero-shot']) for x in r),'| max/min cr %.2f'%(r[0].max()/r[0].min()))
print('Friedman p (active):',E_act.drop_duplicates(['model','task'])[['model','task','friedman_p']].round(5).values.tolist())
print('Friedman p (total):',E_tot.drop_duplicates(['model','task'])[['model','task','friedman_p']].round(5).values.tolist())
# cross model
print('\n=== Llama vs Qwen (CPU+RAM), paired by example (mean over strategies) ===')
for t in TASK:
    w=P[P.task==t].groupby(['model','example_id']).cr.mean().unstack(0)
    print(t,'Qwen %.0f Llama %.0f ratio %.2f  Wilcoxon p=%.5f'%(w[MOD[0]].mean(),w[MOD[1]].mean(),w[MOD[1]].mean()/w[MOD[0]].mean(),wil(w[MOD[1]],w[MOD[0]])))
# mechanism
print('\n=== OLS cr ~ prompt + output tokens (run level) ===')
for m in MOD:
    g=d[d.model==m]; X=np.c_[np.ones(len(g)),g.prompt_tokens,g.output_tokens]; b,res,_,_=np.linalg.lstsq(X,g.cr,rcond=None); pred=X@b
    r2=1-((g.cr-pred)**2).sum()/((g.cr-g.cr.mean())**2).sum(); rho=stats.spearmanr(g.output_tokens,g.cr).correlation
    print(m,'intercept %.1f mWh, prompt %.3f mWh/token, output %.3f mWh/token, R2 %.3f, Spearman(out,cr)=%.3f'%(b[0],b[1],b[2],r2,rho)); out[m]=dict(b=list(b),r2=r2,rho=rho)
# power stability + repeatability
d['cpuW']=d.cpu_energy_kwh*3.6e6/d.latency_sec; d['crW']=d.cr*3.6/d.latency_sec
print('\nCPU+RAM power W mean/sd per model:',d.groupby('model').crW.agg(['mean','std']).round(1).to_dict())
a=d.pivot_table(index=['model','task','strategy','example_id'],columns='rep',values='cr'); dd=((a[2]/a[1]-1).abs()*100)
print('rep-to-rep |diff|%% mean %.1f median %.1f'%(dd.mean(),dd.median()))
for lab,f in (('<=30 tok',lambda x:x<=30),('31-150',lambda x:(x>30)&(x<=150)),('>150',lambda x:x>150)):
    o=d.pivot_table(index=['model','task','strategy','example_id'],columns='rep',values='output_tokens').mean(axis=1); msk=f(o).reindex(a.index)
    print(' ',lab,'n=%d'%msk.sum(),'median |diff| %.1f%%'%dd[msk].median())
same=(d.pivot_table(index=['model','task','strategy','example_id'],columns='rep',values='response_text',aggfunc='first').nunique(axis=1)==1).mean()
print('identical text across reps: %.1f%%'%(same*100))
print('parse rate %.3f, truncated %d, flagged %d'%(d.parsed.mean(),d.truncated.sum(),d.flagged.sum()))
print('total mWh all runs: cr %.0f  total %.0f (Wh)'%(d.cr.sum()/1000,d.tot.sum()/1000))
json.dump(out,open('out/mech.json','w'))
P.to_csv('out/per_example.csv',index=False)
