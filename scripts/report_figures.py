"""Rebuild additional report figures and audits from local archives, without training."""
import ast
from pathlib import Path
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "analysis"
OUT.mkdir(exist_ok=True)
GREEN, NAVY, RUST, GREY = "#146E60", "#183B4B", "#B95129", "#E6EFEB"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":NAVY,
                     "axes.labelcolor":NAVY,"axes.titlecolor":NAVY,"axes.titleweight":"bold",
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#C3D1CE",
                     "xtick.color":NAVY,"ytick.color":NAVY})

def save(fig, name):
    fig.savefig(OUT/(name+".png"), dpi=250, bbox_inches="tight", pad_inches=.17)
    plt.close(fig)

def distributions():
    eda=(RES/"eda_report.md").read_text(encoding="utf8")
    raw=re.findall(r"^- (train|test): .*?类别分布 (\{.*?\})",eda,re.M)
    fig,axes=plt.subplots(1,3,figsize=(11.5,3.45),sharey=True,layout="constrained")
    summary=[]
    for i,(ax,title) in enumerate(zip(axes,["DT-QDC","RACE++","QDIFF"])):
        for j,(split,dct) in enumerate(raw[2*i:2*i+2]):
            counts=ast.literal_eval(dct)
            props=np.array(list(counts.values()))/sum(counts.values())*100
            x=np.arange(len(counts))
            ax.bar(x+(j-.5)*.38,props,.36,color=[GREEN,"#E1A24B"][j],label=split.title())
            for (label,n),v in zip(counts.items(),props):
                summary.append((title,split,label,n,v))
        ax.set_xticks(x,[s.split()[0].title() for s in counts])
        ax.set_title(title,pad=11)
        ax.set_ylim(0,70)
        ax.grid(axis="y",alpha=.15)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Share of split (%)")
    axes[0].legend(ncol=2,frameon=False,loc="upper left")
    pd.DataFrame(summary,columns=["dataset","split","label","n","percent"]).to_csv(OUT/"class_mix.csv",index=False)
    save(fig,"class_mix")

def cost_and_profile():
    runs=pd.read_csv(RES/"summary_all_runs.csv")
    models=["bilstm","bilstm_attn","transformer","qdp_transformer"]
    labels=["Bi-LSTM","Bi-LSTM + Attn","Transformer","QDP-Transformer"]
    colors=["#607884",GREEN,"#3563A0",RUST]
    df=runs.query("seed==42 and task=='classification' and dataset=='qdiff' and input_mode=='q'").set_index("model").loc[models]
    cols=["accuracy","macro_f1","balanced_accuracy","qwk","weighted_f1"]
    df[["params"]+cols].to_csv(OUT/"model_profile.csv")
    fig=plt.figure(figsize=(12,4.8))
    a=fig.add_axes([.075,.24,.39,.61])
    b=fig.add_axes([.565,.23,.36,.63],projection="polar")
    a.set(xscale="log",xlim=(.75,215),ylim=(64.8,70.2),ylabel="Accuracy (%)",xlabel="Parameters (million, log scale)")
    a.set_xticks([1,2,5,10,20,50,100,200],["1","2","5","10","20","50","100","200"])
    a.grid(alpha=.2)
    a.set_axisbelow(True)
    ang=np.linspace(0,2*np.pi,len(cols),endpoint=False)
    b.set_theta_offset(np.pi/2)
    b.set_theta_direction(-1)
    b.set_xticks(ang,["Accuracy","Macro-F1","Balanced ACC","QWK","Weighted F1"])
    b.tick_params(axis="x",pad=14)
    b.set_ylim(0,1)
    b.set_yticks([.25,.5,.75,1],[".25",".50",".75","1"],fontsize=8)
    b.set_rlabel_position(0)
    b.grid(alpha=.3)
    for i,(model,row) in enumerate(df.iterrows()):
        x,y=row.params/1e6,row.accuracy*100
        a.scatter(x,y,color=colors[i],s=70,zorder=3)
        a.annotate(f"{y:.2f}%",(x,y),xytext=(8 if i<2 else -8,7 if i!=3 else -13),textcoords="offset points",ha="left" if i<2 else "right",color=colors[i],weight="bold")
        vals=row[cols].astype(float).to_numpy()
        b.plot(np.r_[ang,ang[0]],np.r_[vals,vals[0]],color=colors[i],lw=1.7,ls=["-","--","-",":"][i],marker=["o","s","^","x"][i],ms=4,label=labels[i])
    fig.legend(loc="lower center",ncol=4,frameon=False,fontsize=11)
    save(fig,"profile")

def confidence():
    df=pd.read_csv(next((ROOT/"saved_models/qdiff").glob("*classification*/predictions_test.csv")))
    conf=df[["prob_0","prob_1","prob_2"]].max(axis=1)
    assert len(df)==342 and conf.between(0,1).all()
    df["confidence"]=conf
    df["correct"]=df.y_true_class==df.y_pred_class
    df["extreme"]=(df.y_true_class-df.y_pred_class).abs()==2
    bins=["<60%","60–80%","80–90%","≥90%"]
    key=pd.cut(conf,[0,.6,.8,.9,np.inf],labels=bins,right=False)
    g=df.groupby(key,observed=True).agg(n=("id","size"),mean_prob=("confidence","mean"),acc=("correct","mean"),correct=("correct","sum"),extreme=("extreme","sum"))
    g.index.name="bin"
    g.to_csv(OUT/"confidence.csv")
    print(g, "ECE", np.average(abs(g.mean_prob-g.acc),weights=g.n))
    fig,a=plt.subplots(figsize=(10,3.1),layout="constrained")
    for i,(_,r) in enumerate(g.iterrows()):
        a.plot([r.mean_prob*100,r.acc*100],[i,i],lw=4,c="#BCD4CE",zorder=1)
        for k,(v,color) in enumerate([(r.acc,GREEN),(r.mean_prob,RUST)]):
            a.scatter(v*100,i,s=75,c=color,zorder=3,label=["Observed accuracy","Mean confidence"][k] if i==0 else None)
            left=(v==min(r.acc,r.mean_prob))
            a.annotate(f"{v:.1%}",(100*v,i),xytext=(-9 if left else 9,-4),textcoords="offset points",ha="right" if left else "left",color=color)
    a.set_yticks(range(4),[f"{name}    (n={n})" for name,n in zip(bins,g.n)])
    a.set(xlim=(40,106),ylim=(3.45,-.55),xticks=range(40,101,10))
    a.grid(axis="x",alpha=.18)
    a.legend(loc="lower center",ncol=2,bbox_to_anchor=(.5,1),frameon=False)
    save(fig,"confidence")
    dt=pd.read_csv(next((ROOT/"saved_models/dtqdc").glob("*regression*/predictions_test.csv")))
    dt["bias"]=dt.y_pred_score-dt.y_true_label
    groups=pd.cut(dt.y_pred_score,[0,.1,.2,.3,np.inf],right=False)
    dt.groupby(groups,observed=True).agg(n=("id","size"),mean_prediction=("y_pred_score","mean"),
        mean_label=("y_true_label","mean"),bias=("bias","mean")).to_csv(OUT/"regression_bins.csv")
    dt.loc[[dt.bias.idxmin(),dt.bias.idxmax()]].to_csv(OUT/"largest_errors.csv",index=False)
    rows=[]
    for seed in (42,43,44):
        pair=[pd.read_csv(RES/"paired"/f"{name}_{seed}_predictions_test.csv").set_index("id",verify_integrity=True).sort_index() for name in ("bilstm","bilstm_attn")]
        assert pair[0].y_true_class.equals(pair[1].y_true_class)
        u,v=[p.y_true_class==p.y_pred_class for p in pair]
        rows.append((seed,(u&v).sum(),(u&~v).sum(),(~u&v).sum(),(~u&~v).sum()))
    print(rows)
    pd.DataFrame(rows,columns=["seed","both_correct","base_only","attention_only","both_wrong"]).to_csv(OUT/"paired_outcomes.csv",index=False)

def pipeline():
    fig,a=plt.subplots(figsize=(11.5,4.3))
    a.axis("off")
    a.set(xlim=(0,12),ylim=(0,5))
    def box(x,y,w,title,shape,fill=GREY):
        a.add_patch(FancyBboxPatch((x,y-.55),w,1.1,boxstyle="round,pad=.035,rounding_size=.09",facecolor=fill,edgecolor="none"))
        c=NAVY if fill==GREY else "white"
        a.text(x+w/2,y+.17,title,ha="center",va="center",color=c,weight="bold",fontsize=11.5)
        a.text(x+w/2,y-.21,shape,ha="center",va="center",color=c,fontsize=10.5)
    def arrow(x,y,u,v):
        a.annotate("",(u,v),(x,y),arrowprops=dict(arrowstyle="-|>",color="#597770",lw=1.4))
    box(.05,2.5,1.92,"Embedding","B × T × 128",NAVY)
    box(2.45,2.5,2,"2 × Bi-LSTM","B × T × 256",GREEN)
    arrow(2,2.5,2.42,2.5)
    for y,k in zip([4.18,2.5,.82],["Attention","Masked mean","Masked max"]):
        box(5.12,y,2.16,k,"B × 256",RUST if y>4 else GREY)
        arrow(4.47,2.5,5.09,y)
        arrow(7.31,y,7.94,2.5)
    box(7.98,2.5,1.62,"Concat","B × 768",GREEN)
    box(10.12,2.5,1.82,"MLP","B × output",NAVY)
    arrow(9.63,2.5,10.1,2.5)
    a.text(2.26,1.2,"Packed valid tokens",ha="center",color=GREEN)
    a.text(9.8,1.15,"Regression  /  Class  /  Ordinal",ha="center",color=GREEN)
    save(fig,"attention_path")

if __name__=="__main__":
    distributions()
    cost_and_profile()
    confidence()
    pipeline()

