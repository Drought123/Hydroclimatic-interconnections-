"""Regional pentad analysis. Run python analysis.py, then python figures.py."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[k]='1'
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy import stats,ndimage,fft
from tigramite import data_processing as pp
from tigramite.pcmci import PCMCI
from tigramite.independence_tests.parcorr import ParCorr

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'data'
OUT.mkdir(exist_ok=True)
regions='CNE HR NE NW SP WC'.split()
V=['PRCP','SM','EVAP','TEMP']
pairs=list(combinations(V,2))
T=2922
dates=pd.date_range('1981-01-01',periods=T,freq='5D')
def read(r):
    d=pd.read_csv(ROOT/'input'/f'{r}.csv')[V]
    assert d.shape==(T,4) and np.isfinite(d.values).all()
    return d

def save(name,rows,header):
    df=pd.DataFrame(rows,columns=header.split())
    df.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g')
    return df

def pcmci(r,d):
    # Positive lags only in PC parent selection. Lag 0 is an undirected MCI test.
    alg=PCMCI(dataframe=pp.DataFrame(d.to_numpy(),var_names=V),cond_ind_test=ParCorr(significance='analytic'))
    res=alg.run_pcmci(tau_min=0,tau_max=6,pc_alpha=.05)
    rows=[]
    for i,x in enumerate(V):
        for j,y in enumerate(V):
            for k in range(7):
                if k==0 and i>=j: continue
                rows.append([r,x,y,k,res['val_matrix'][i,j,k],res['p_matrix'][i,j,k]])
    return rows

def ccf(x,y):
    # Exact overlap Pearson coefficients. Null: 1999 random circular shifts
    # excluding +/- 12. Recompute each null correlation on the same overlap.
    rows=[]
    shifts=rng.choice(np.arange(13,T-12),1999,replace=False)
    for k in range(-6,7):
        a=x[max(0,-k):T-max(0,k)]
        b=y[max(0,k):T-max(0,-k)]
        val=np.corrcoef(a,b)[0,1]
        # Circular cross-product with a zero-padded, centred series
        v=np.zeros(T);v[max(0,k):T-max(0,-k)]=a-a.mean()
        numerator=fft.irfft(np.conj(fft.rfft(v))*fft.rfft(y),n=T)
        starts=(shifts+max(0,k))%T
        sums=[]
        for p in [y,y*y]:
            c=np.r_[0,np.cumsum(np.tile(p,2))]
            sums.append(c[starts+len(a)]-c[starts])
        null=numerator[shifts]/np.sqrt(v.dot(v)*(sums[1]-sums[0]**2/len(a)))
        rows.append([k,k*5,len(a),val,(1+sum(abs(null)>=abs(val)))/2000])
    return rows

# Morlet CWT, omega0=6. Gaussian time smoothing and 0.6-octave scale smoothing.
period=2**np.arange(np.log2(3),np.log2(300)+.001,1/12)
scales=period*(6+np.sqrt(38))/(4*np.pi)
coi=np.sqrt(2)*scales[:,None]<=np.minimum(np.arange(T),np.arange(T)[::-1])
N=fft.next_fast_len(T+int(10*scales.max()))
omega=2*np.pi*fft.fftfreq(N)
psi=np.exp(-.5*(scales[:,None]*omega-6)**2)*(omega>0)
def transform(x):
    # W/sqrt(scale), so products already include inverse scale.
    return fft.ifft(psi*fft.fft(x-x.mean(),n=N))[:,:T]
def smooth(z):
    a=np.array([ndimage.gaussian_filter1d(line,sigma=s,mode='constant') for line,s in zip(z,scales)])
    return ndimage.uniform_filter1d(a,7,axis=0,mode='nearest')
def wave(d,r):
    w={v:transform(d[v].values) for v in V}
    power={v:smooth(abs(w[v])**2) for v in V}
    grids={'period_pentads':period,'inside_coi':coi,'row':np.arange(1,T+1)}
    for x,y in pairs:
        xy=smooth(w[x]*np.conj(w[y]))
        rsq=np.clip(abs(xy)**2/(power[x]*power[y]),0,1)
        grids[x+'_'+y+'_R2']=rsq.astype('float32')
        grids[x+'_'+y+'_phase_rad']=np.angle(xy).astype('float32')
        for a,b in [(3,12),(12,36),(36,90),(90,180),(180,300)]:
            z=rsq[(period[:,None]>=a)&(period[:,None]<b)&coi]
            bands.append([r,x,y,a,b,len(z),z.mean(),np.median(z)])
    np.savez_compressed(OUT/f'wavelet_{r}.npz',**grids)

if __name__=='__main__':
    rng=np.random.default_rng(20261221)
    desc=[];cc=[];links=[];bands=[];conditional=[];events=[];composite=[];joint=[];samples=[]
    for r in regions:
        print(r,flush=True)
        d=read(r)
        for v in V:
            z=d[v]
            desc.append([r,v,len(z),z.mean(),z.std(),*z.quantile([0,.25,.5,.75,1]),z.autocorr()])
        links.extend(pcmci(r,d))
        wave(d,r)
        pr=d.PRCP.values
        lo,hi=np.quantile(pr,[.1,.9])
        groups=np.where(pr<=lo,'Deficit',np.where(pr>=hi,'Surplus','Middle'))
        samples.append(d.assign(Region=r,Row=np.arange(1,T+1),Start_assumed=dates,Group=groups))
        for g in ['Deficit','Middle','Surplus']:
            for v in V:
                z=d[v][groups==g]
                conditional.append([r,v,g,lo,hi,len(z),z.mean(),z.std(),*z.quantile([0,.25,.5,.75,1])])
        # Most extreme pentad in each run. Rank by within-tail empirical extremeness;
        # retain non-overlapping 13-pentad windows across both signs.
        rank=stats.rankdata(pr)/(T+1)
        candidates=[]
        for g in ['Deficit','Surplus']:
            labels,count=ndimage.label(groups==g)
            for j in range(1,count+1):
                idx=np.where(labels==j)[0]
                t=idx[np.argmax(abs(rank[idx]-.5))]
                candidates.append((min(rank[t],1-rank[t]),t,g,idx[0],idx[-1]))
        chosen=[]
        for _,t,g,start,end in sorted(candidates):
            if 6<=t<T-6 and all(abs(t-s)>12 for s in chosen):
                chosen.append(t)
                events.append([r,g,t+1,str(dates[t].date()),start+1,end+1,pr[t]])
        for g in ['Deficit','Surplus']:
            idx=[t for t in chosen if groups[t]==g]
            draws=rng.integers(0,len(idx),(2000,len(idx)))
            for v in V:
                a=d[v].values[np.array(idx)[:,None]+np.arange(-6,7)]
                boot=a[draws].mean(1)
                for j in range(13):
                    composite.append([r,g,v,j-6,len(idx),a[:,j].mean(),np.median(a[:,j]),*np.quantile(boot[:,j],[.025,.975])])
        for x,y in pairs:
            a,b=d[x].values,d[y].values
            cc.extend([[r,x,y]+line for line in ccf(a,b)])
            kde=stats.gaussian_kde([a,b])
            gx,gy=[np.linspace(z.min()-.2*z.std(),z.max()+.2*z.std(),100) for z in [a,b]]
            X,Y=np.meshgrid(gx,gy)
            pdf=kde([X.ravel(),Y.ravel()]).reshape(X.shape)
            np.savez_compressed(OUT/f'density_{r}_{x}_{y}.npz',x=gx,y=gy,pdf=pdf)
            for tx in ['Low','High']:
                for ty in ['Low','High']:
                    def tail(z,t):
                        return z<=np.quantile(z,.1) if t=='Low' else z>=np.quantile(z,.9)
                    u,v=tail(a,tx),tail(b,ty)
                    joint.append([r,x,y,tx,ty,u.sum(),v.sum(),sum(u&v),np.mean(u&v),np.mean(u)*np.mean(v),np.mean(u&v)/(u.mean()*v.mean()),np.corrcoef(a,b)[0,1],stats.spearmanr(a,b).statistic])
    pd.concat(samples).to_csv(OUT/'series.csv',index=False)
    save('statistics',desc,'Region Variable n Mean SD Min Q1 Median Q3 Max Lag1')
    save('conditional',conditional,'Region Variable Group PRCP_P10 PRCP_P90 n Mean SD Min Q1 Median Q3 Max')
    save('events',events,'Region Group Peak_row Start_assumed Run_first_row Run_last_row PRCP')
    save('composites',composite,'Region Group Variable Lag n Mean Median Lower95 Upper95')
    save('wavelet_bands',bands,'Region X Y Period_min Period_max Cells Mean_R2 Median_R2')
    save('joint',joint,'Region X Y X_tail Y_tail nx ny n_joint Probability Independent_ratio_base Lift Pearson Spearman')
    for name,rows,cols in [('pcmci',links,'Region X Y Lag MCI p'),('ccf',cc,'Region X Y Lag Days n r p')]:
        df=pd.DataFrame(rows,columns=cols.split())
        df['q_BH']=stats.false_discovery_control(df.p)
        df.to_csv(OUT/(name+'.csv'),index=False)
