import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.linewidth":0.6,"pdf.fonttype":42})
import os
T=json.load(open(os.path.join(os.environ.get("RES","results_q"),"thresholds_all.json")))
G=[64,128,256]
def tj(s): return [[T[f"{s}_{L}"][i] for L in G] for i in (0,1)]
rows=[("Channel-wise angles",tj("base")),("Ball encoding",tj("II")),("Centered RGB cube",tj("cube")),
      ("MSR-QCI cube",tj("hu")),("Fibonacci (pure states)",tj("fib")),
      ("Cubic lattice",[[14.409,16.437,18.433],[16.871,18.896,20.876]]),
      ("FCC lattice",[[14.383,16.391,18.395],[16.719,18.717,20.720]]),
      ("Hexagonal lattice ($C_6$)",[[14.47,16.47,18.48],[16.95,18.95,20.97]])]
# bounds (delta=0.01)
d=0.01; lg=np.log(1/(8*d*(1-2*d)))
def cM(M):
    w1=min(1,(2*(np.pi+2)/(0.158*M))**(1/3)); return 0.25*(2*(np.pi+2*w1)/0.158)**(2/3)
def cor2(L):
    N=L-1;M=L**3;dd=[];w=[]
    for e in range(1,2*N):
        m=min(e,2*N-e); z=1-e/N; rad=np.sqrt(1-z*z); D=np.arange(e%2,m+1,2); D=D[D>0]
        dd.append(2*(D/m*rad)*np.sin(np.pi/(6*D))); w.append(3*D)
    F=1-np.concatenate(dd)**2/4; w=np.concatenate(w).astype(float)
    lo,hi=1.0,2.0**30
    for _ in range(200):
        mid=np.sqrt(lo*hi)
        if np.sum(w*(1-np.sqrt(1-F**mid)))/M>d: lo=mid
        else: hi=mid
    return np.log2(hi)
bounds=[("Upper bound, ball (worst case)",[np.log2(72*(L-1)**2*np.log(6/d)) for L in G]),
        ("Lower bound, ball codebook",[cor2(L) for L in G]),
        ("Lower bound, pure states",[np.log2(max((1-d)*L**3-1,(L**3/8-1)*lg)) for L in G]),
        ("Lower bound, any code",[np.log2((L**2/cM(L**3)-1)*lg) for L in G])]
print("bounds:",[(n,np.round(v,2)) for n,v in bounds])
col=["#257de0","#f47230","#00b894"]; mk=["o","s","^"]; lab=["$64^3$","$128^3$","$256^3$"]
CAP=24.0
def panel(ax,idx,show_bounds):
    items=[(n,v[idx]) for n,v in rows]+([(n,v) for n,v in bounds] if show_bounds else [])
    y=np.arange(len(items))[::-1]
    for yi,(name,vals) in zip(y,items):
        isb=name.startswith(("Upper","Lower"))
        fin=[v for v in vals if v is not None]
        if len(fin)>1: ax.plot([min(fin),max(fin)],[yi,yi],color="#c8c8c8",lw=0.8,zorder=1)
        for g,v in enumerate(vals):
            if v is None:
                ax.annotate("",xy=(CAP+0.75,yi),xytext=(CAP+0.2,yi),arrowprops=dict(arrowstyle="-|>",color=col[g],lw=1),zorder=3)
                ax.text(CAP+0.85,yi,"$>2^{24}$",va="center",ha="left",fontsize=6.5,color="#444444")
                continue
            ax.scatter(v,yi,s=26,marker=mk[g],zorder=3,edgecolors=col[g] if isb else "white",
                       facecolors="white" if isb else col[g],linewidths=1.0 if isb else 0.5)
    if show_bounds: ax.axhline(len(bounds)-0.5,color="#999999",lw=0.6,ls=(0,(3,2)))
    ax.set_yticks(y); ax.set_yticklabels([n for n,_ in items])
    ax.set_xlabel("Shots per pixel, $\\log_2 n$")
    ax.set_xlim(11,27.2); ax.set_xticks([12,15,18,21,24])
    ax.grid(axis="x",color="#e6e6e6",lw=0.5); ax.set_axisbelow(True)
    for s in ("top","right"): ax.spines[s].set_visible(False)
    ax.tick_params(length=2,width=0.6)
from matplotlib.lines import Line2D
handles=[Line2D([],[],marker=mk[g],color="none",markerfacecolor=col[g],markeredgecolor="white",markersize=6,label=lab[g]) for g in range(3)]
for idx,fn,b,title in ((0,"fig2a_50pct_rev.pdf",False,"50% exact recovery"),(1,"fig2b_99pct_rev.pdf",True,"99% exact recovery")):
    fig,ax=plt.subplots(figsize=(3.5,3.0 if not b else 3.9))
    panel(ax,idx,b); ax.set_title(title,fontsize=8.5,loc="left",pad=16)
    ax.legend(handles=handles,frameon=False,fontsize=6.6,loc="lower left",bbox_to_anchor=(0.0,1.0),ncol=3,handletextpad=0.1,columnspacing=0.7,borderaxespad=0.1)
    fig.tight_layout(); fig.savefig(fn); fig.savefig(fn.replace(".pdf",".png"),dpi=200); plt.close(fig)
print("written")
