"""Render all analyses after analysis.py. Optional: python figures.py 03 06"""
from analysis import *
import sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm,colors
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
for f in ['Times.TTF','Timesbd.TTF']:
    for p in [ROOT/f,ROOT.parent/f]:
        if p.exists():fm.fontManager.addfont(p)
ink='#122d42'; blue='#006b9e'; red='#c44820'; grey='#89949d'
mpl.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif','DejaVu Serif'],
'font.size':10,'axes.titlesize':12,'axes.titleweight':'bold','pdf.fonttype':42,'text.color':ink,
'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':'#536776',
'axes.linewidth':.7,'axes.spines.right':False,'axes.spines.top':False,
'xtick.labelsize':9,'ytick.labelsize':9,'xtick.major.size':3,'ytick.major.size':3})
F=ROOT/'figures';F.mkdir(exist_ok=True)
def selected(code):return len(sys.argv)==1 or code in sys.argv
def table(key):return pd.read_csv(OUT/(key+'.csv'))
def canvas(title,sub,n=2,m=3,h=6.3):
    fig,ax=plt.subplots(n,m,figsize=(9,h),squeeze=False)
    fig.subplots_adjust(left=.075,right=.98,bottom=.105,top=1-.94/h,hspace=.42,wspace=.26)
    fig.text(.04,1-.34/h,title,fontsize=17,weight='bold')
    fig.text(.04,1-.57/h,sub,fontsize=10.5,color='#3b5568')
    for i,a in enumerate(ax.flat):
        if n*m==6:a.set_title(f'({chr(97+i)})  {regions[i]}',loc='left',pad=5)
    return fig,ax
def export(fig,key,footer):
    print(key,flush=True)
    fig.text(.04,.029,footer,fontsize=9.4,color='#324e60')
    fig.savefig(F/(key+'.pdf'),dpi=300)
    fig.savefig(F/(key+'.jpg'),dpi=600,pil_kwargs={'quality':95,'subsampling':0})
    plt.close(fig)
def scale(fig,obj,label,ticks):
    c=fig.colorbar(obj,cax=fig.add_axes([.32,.082,.45,.016]),orientation='horizontal',ticks=ticks)
    c.outline.set_visible(False)
    if c.solids is not None:c.solids.set_rasterized(False)
    fig.text(.29,.084,label,ha='right',fontsize=9)
def legend(fig,labels,cols):
    fig.legend([Line2D([],[],lw=3,color=c) for c in cols],labels,ncol=len(cols),loc='upper right',
               bbox_to_anchor=(.98,.971),frameon=False,fontsize=10,handlelength=1.25,columnspacing=1.2)
if selected('01'):
    cc=table('ccf')
    fig,axes=canvas('Lagged cross-correlations','Pearson r for X(t) and Y(t + lag)   /   Positive lag means X leads Y. One pentad equals five days.',3,2,8.6)
    fig.subplots_adjust(left=.131,bottom=.161,hspace=.47,wspace=.42)
    for r,a in zip(regions,axes.flat):
        z=cc[cc.Region==r]
        mat=z.r.values.reshape(6,13)
        obj=a.imshow(mat,vmin=-1,vmax=1,cmap='RdBu',aspect='auto')
        a.set_xticks(range(13),range(-6,7));a.set_yticks(range(6),[x+' / '+y for x,y in pairs],fontsize=8)
        a.spines[:].set_visible(False);a.tick_params(length=0)
        for i,row in enumerate(mat):
            j=abs(row).argmax()
            a.add_patch(plt.Rectangle((j-.47,i-.47),.94,.94,fill=False,color=ink,lw=1.15))
            for k,v in enumerate(row):
                a.text(k,i,('%.2f'%(v if abs(v)>=.005 else 0)).replace('0.','.').replace('-','−'),ha='center',va='center',fontsize=7.1,color='white' if abs(v)>.57 else ink)
    scale(fig,obj,'Correlation',[-1,-.5,0,.5,1])
    export(fig,'01_Cross_correlation','Boxes mark the largest absolute correlation in each row. Lag is in pentads. Circular-shift tests and adjusted p-values are in ccf.csv.')
if selected('02'):
    links=table('pcmci')
    for lagged in [False,True]:
        fig,axes=canvas('PCMCI   /   '+('Lagged network' if lagged else 'Same-pentad network'),
            ('Arrows show earlier to later variables. Labels give signed MCI and lag in pentads in parentheses.' if lagged else
             'Undirected links show same-pentad conditional associations. Labels give signed partial correlations.'),h=6.2)
        fig.subplots_adjust(left=.045,right=.97,bottom=.095,hspace=.28,wspace=.16)
        legend(fig,['Positive','Negative'],[blue,red])
        for r,a in zip(regions,axes.flat):
            a.axis('off');a.set(xlim=(0,1),ylim=(0,1))
            pos=dict(zip(['PRCP','SM','TEMP','EVAP'],np.array([[.17,.84],[.83,.84],[.17,.15],[.83,.15]])))
            z=links[(links.Region==r)&(links.X!=links.Y)&(links.q_BH<.05)&(abs(links.MCI)>=.1)&((links.Lag>0)==lagged)]
            z=z.loc[z.MCI.abs().sort_values(ascending=False).index].drop_duplicates(['X','Y'])
            for row in z.itertuples():
                x,y,val=row.X,row.Y,row.MCI
                u,v=pos[x],pos[y];both=((z.X==y)&(z.Y==x)).any()
                diag=np.all(abs(u-v)>.1)
                rad=.25 if both else 0
                c=blue if val>0 else red
                style='-|>' if lagged else '-'
                a.add_patch(FancyArrowPatch(u,v,arrowstyle=style,shrinkA=10 if abs(u[0]-v[0])<.01 else 17,shrinkB=10 if abs(u[0]-v[0])<.01 else 18,
                    connectionstyle=f'arc3,rad={rad}',color=c,lw=.7+3*abs(val),mutation_scale=12))
                mid=(u+v)/2
                if both:mid+=np.array([v[1]-u[1],u[0]-v[0]])*.14
                if diag and not both:mid=.29*u+.71*v
                s=f'{val:+.2f}'+(f' ({row.Lag})' if lagged else '')
                a.text(*mid,s,ha='center',va='center',color=c,fontsize=8.4,weight='bold',bbox=dict(facecolor='white',edgecolor='none',pad=.6))
            for v,p in pos.items():
                a.text(*p,v,ha='center',va='center',fontsize=9.5,weight='bold',bbox=dict(boxstyle='round,pad=.38',facecolor='#e7f1f4',edgecolor='#678494',lw=.75))
        export(fig,'02b_Lagged' if lagged else '02a_Contemporaneous',
               'ParCorr   /   BH q < 0.05 and |MCI| ≥ 0.10. Only the strongest qualifying lag per ordered pair is shown. Self-links are in pcmci.csv.' if lagged else
               'ParCorr   /   BH q < 0.05 and |MCI| ≥ 0.10. Line width indicates absolute MCI. No direction is inferred at lag zero.')
if selected('04'):
    s=table('series')
    fig,axes=canvas('Anomalies by precipitation class','Regional PRCP thresholds   /   Deficit ≤ P10, surplus ≥ P90, middle between P10 and P90.',3,2,8.1)
    legend(fig,['Deficit','Middle','Surplus'],[red,grey,blue])
    fig.subplots_adjust(hspace=.48)
    for r,a in zip(regions,axes.flat):
        for j,(g,c) in enumerate(zip(['Deficit','Middle','Surplus'],[red,grey,blue])):
            z=s[(s.Region==r)&(s.Group==g)]
            a.boxplot([z[v] for v in V[1:]],positions=np.arange(3)+(j-1)*.24,widths=.19,whis=(5,95),patch_artist=True,
                   showfliers=False,boxprops=dict(facecolor=colors.to_rgba(c,.38),edgecolor=c),
                   medianprops=dict(color=ink,lw=1.2),whiskerprops=dict(color=c),capprops=dict(color=c))
        a.set_xticks(range(3),V[1:]);a.set_xlim(-.55,2.55)
        a.set_ylim(-1.85,1.85);a.set_yticks([-1.5,-1,-.5,0,.5,1,1.5])
    fig.supylabel('Standardized anomaly',x=.009,fontsize=11)
    export(fig,'04_Conditional','Boxes span P25–P75. Dark lines indicate medians. Whiskers extend to observations within P5–P95. All pentads enter the summaries.')
if selected('05'):
    b=table('composites')
    fig,axes=canvas('Anomalies around precipitation events','Mean standardized anomaly from 30 days before to 30 days after the selected precipitation peak.',6,4,10.1)
    legend(fig,['Deficit','Surplus'],[red,blue]);fig.subplots_adjust(left=.117,wspace=.28,hspace=.31,bottom=.096,top=.878)
    for j,v in enumerate(V):
        data=b[b.Variable==v]
        limits=[data.Lower95.min()-.055,data.Upper95.max()+.055]
        for i,r in enumerate(regions):
            a=axes[i,j];a.axvline(0,color=grey,ls=':',lw=.7)
            if i==0:a.set_title(v,pad=6)
            for g,c in zip(['Deficit','Surplus'],[red,blue]):
                t=data[(data.Region==r)&(data.Group==g)]
                a.plot(t.Lag,t.Mean,color=c,lw=1.45)
                a.fill_between(t.Lag.to_numpy(),t.Lower95.to_numpy(),t.Upper95.to_numpy(),color=c,alpha=.18,lw=0)
            a.set_ylim(limits);a.set_xlim(-6,6);a.set_xticks([-6,-3,0,3,6])
            a.tick_params(labelbottom=i==5,labelsize=8)
            if j==0:a.text(-.39,.5,r,transform=a.transAxes,rotation=90,va='center',ha='center',weight='bold',fontsize=11)
    fig.text(.54,.055,'Lag relative to event peak (pentads)',ha='center')
    export(fig,'05_Events','Shading shows pointwise 95% event-bootstrap intervals. Windows do not overlap. Each variable has its own vertical scale.')
for x,y in pairs:
    if selected('03'):
        fig,axes=canvas('Wavelet coherence   /   '+x+' and '+y,'Morlet squared coherence by period and year. Grey areas are outside the reliable cone of influence.',3,2,8.4)
        fig.subplots_adjust(left=.092,hspace=.42,bottom=.155,wspace=.19)
        for r,a in zip(regions,axes.flat):
            with np.load(OUT/f'wavelet_{r}.npz') as z:
                p=z['period_pentads']
                mask=z['inside_coi']
                mat=np.ma.masked_where(~mask,z[x+'_'+y+'_R2'])
                obj=a.imshow(mat,origin='lower',extent=(1981,2021,np.log2(p[0])-1/24,np.log2(p[-1])+1/24),
                             interpolation='nearest',aspect='auto',vmin=0,vmax=1,cmap='viridis')
                a.set_facecolor('#d9dee1');a.set_yticks(range(2,9),[4,8,16,32,64,128,256])
                a.set_xticks([1981,1990,2000,2010,2020]);a.tick_params(labelsize=8)
        fig.supylabel('Period (pentads)',x=.018,fontsize=11)
        scale(fig,obj,'Squared coherence',[0,.2,.4,.6,.8,1])
        export(fig,'03_Wavelet_'+x+'_'+y,'Time assumes consecutive five-day observations from January 1981. Coherence is descriptive. No significance threshold is applied.')
    if selected('06'):
        fig,axes=canvas('Joint probability density   /   '+x+' and '+y,'Gaussian kernel estimates with a common logarithmic density scale. Dashed lines mark the regional 10th and 90th percentiles.',3,2,8.5)
        fig.subplots_adjust(left=.097,hspace=.41,wspace=.21,bottom=.196)
        pooled=pd.concat([read(r) for r in regions])
        bounds={v:(pooled[v].min()-.05,pooled[v].max()+.05) for v in [x,y]}
        for r,a in zip(regions,axes.flat):
            d=read(r)
            with np.load(OUT/f'density_{r}_{x}_{y}.npz') as z:
                pdf=z['pdf']
                obj=a.pcolormesh(z['x'],z['y'],np.ma.masked_less(pdf,.001),cmap='magma_r',
                        norm=colors.LogNorm(.001,10),shading='auto',rasterized=True)
            for u in d[x].quantile([.1,.9]):a.axvline(u,color='#486073',ls='--',lw=.65)
            for u in d[y].quantile([.1,.9]):a.axhline(u,color='#486073',ls='--',lw=.65)
            a.set_xlim(bounds[x]);a.set_ylim(bounds[y])
            a.text(.98,1.025,'Spearman ρ = %.2f'%stats.spearmanr(d[x],d[y]).statistic,ha='right',transform=a.transAxes,fontsize=9)
        fig.supylabel(y+' anomaly',x=.014,fontsize=11)
        fig.text(.53,.142,x+' anomaly',ha='center',fontsize=11)
        scale(fig,obj,'Density',[.001,.01,.1,1,10])
        export(fig,'06_Density_'+x+'_'+y,'White indicates density below 0.001 or outside the evaluation grid. Joint tail probabilities in joint.csv use observed counts.')
