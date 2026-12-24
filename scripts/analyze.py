"""Rebuild report figures from the archived runs and demo predictions."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

root = Path(__file__).resolve().parents[1]
out = root / "results/analysis"
out.mkdir(exist_ok=True)
teal, navy, orange = "#00796D", "#193C53", "#C35B30"
plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "text.color":navy,
                     "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#C5D5D6","axes.titleweight":"bold",
                     "axes.titlecolor":navy, "xtick.color":navy, "ytick.color":navy})
def save(name):
    plt.tight_layout(pad=1.35)
    plt.savefig(out / (name+".png"),dpi=210,bbox_inches="tight",facecolor="white")
    plt.close()

def compare():
    all_runs = pd.read_csv(root/"results/summary_all_runs.csv")
    fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True)
    rows=[]
    for ax,(ds,task,mode,title) in zip(axes,[("dtqdc","regression","qo","DT-QDC"),
                                          ("racepp","classification","qoc","RACE++"),
                                          ("qdiff","classification","q","QDIFF")]):
        group = all_runs.query("dataset==@ds and task==@task and seed==42 and input_mode==@mode")
        metric = "rmse" if ds=="dtqdc" else "accuracy"
        keys=["mean","tfidf_ridge" if ds=="dtqdc" else "tfidf_logreg","bilstm","bilstm_attn","transformer","qdp_transformer"]
        group = group.set_index("model").loc[keys]
        rows.append(group[metric].to_numpy())
        vals=group[metric].to_numpy()
        ax.set_title(title+"   /   "+("RMSE ↓" if ds=="dtqdc" else "ACC ↑"),pad=14)
        ax.barh(range(6),vals,color=["#BCCFD2","#89A7AE","#537889",navy,teal,orange],height=.59)
        ax.set_xlim(0,max(vals)*1.38)
        for i,v in enumerate(vals):
            ax.text(v+.02*max(vals),i,f"{v:.4f}",va="center")
        ax.set_yticks(range(6),["Constant","TF-IDF","Bi-LSTM","+ Attention","Transformer","QDP-Transformer"])
        ax.tick_params(length=0)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    save("overview")
    print(np.array(rows))
def diagnostics():
    dirs=[next((root/"saved_models").glob(p)) for p in ("dtqdc/*regression*","qdiff/*classification*")]
    fig,axes=plt.subplots(1,2,figsize=(11,3.8))
    for ax,d,name in zip(axes,dirs,["DT-QDC   /   MSE","QDIFF   /   Cross-entropy"]):
        h=pd.read_csv(d/"history.csv")
        for k,c in [("train",teal),("val",orange)]:
            ax.plot(h.epoch,h[k+"_loss"],"o-",color=c,label=k,ms=4,lw=2)
        ax.axvline(2 if d==dirs[0] else 7,ls="--",color=navy,lw=1,label="selected")
        ax.set(title=name,xlabel="Epoch",xticks=h.epoch)
        ax.legend(frameon=False,ncol=3,fontsize=9)
        ax.grid(axis="y",alpha=.18)
    save("loss")
    dt,q=[pd.read_csv(d/"predictions_test.csv") for d in dirs]
    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.3))
    a.scatter(dt.y_true_label,dt.y_pred_score,alpha=.29,color=teal,s=13,edgecolors="none")
    a.plot([0,1],[0,1],"--",color=orange,lw=1.4)
    a.set(xlim=(0,1),ylim=(0,1),xlabel="Observed error rate",ylabel="Predicted error rate",title="DT-QDC   /   n = 1,496")
    a.set_aspect("equal")
    cm=confusion_matrix(q.y_true_class,q.y_pred_class)
    b.imshow(cm,cmap="BuGn",vmin=0,vmax=cm.max()*1.1)
    for (i,j),v in np.ndenumerate(cm):
        b.text(j,i,str(v),ha="center",va="center",color="white" if v>cm.max()*.6 else navy,fontsize=15)
    for f in (b.set_xticks,b.set_yticks):
        f(range(3),["Easy","Medium","Hard"])
    b.set(xlabel="Predicted",ylabel="Observed",title="QDIFF   /   n = 342")
    save("diagnostics")
    print(cm,roc_auc_score(q.y_true_class,q[["prob_0","prob_1","prob_2"]],multi_class="ovr"))
    print(dt.assign(error=dt.y_pred_score-dt.y_true_label).groupby(dt.y_true_label.ge(.4)).error.agg(["mean","size"]))
    print(q.loc[(q.y_true_class-q.y_pred_class).abs()==2].head(2).to_string(index=False))
def architecture():
    fig,ax=plt.subplots(figsize=(11,5.4))
    ax.axis("off")
    ax.set(xlim=(0,12),ylim=(-.3,6.5))
    for j,labels in enumerate([
        ["Bi-LSTM + Attention","Embedding","Packed Bi-LSTM","Attention + mean + max","MLP"],
        ["MS-AttnNet","CNN (2, 3, 5) + Bi-LSTM","Gated residual fusion","4-head attention + mean + max","26 features + gated fusion"],
        ["QDP-Transformer","RoBERTa encoder","Weighted top 4 layers","Token attention + mean","26 features + gated fusion"]]):
        for i,t in enumerate(labels):
            x,y=2+j*4,6-i*1.14
            ax.add_patch(FancyBboxPatch((x-1.82,y-.36),3.64,.72,boxstyle="round,pad=0.03,rounding_size=.10",facecolor=(navy if not j else teal) if not i else "#EAF3F2",edgecolor="none"))
            ax.text(x,y,t,ha="center",va="center",color="white" if not i else navy,fontsize=11 if not i else 10,weight="bold" if not i else "normal")
            ax.annotate("",(x,y-.77),(x,y-.36),arrowprops=dict(arrowstyle="->",color=navy))
    ax.add_patch(FancyBboxPatch((.18,-.13),11.64,.75,boxstyle="round,pad=.04",facecolor=navy,edgecolor="none"))
    ax.text(6,.24,"Task head      /      Regression     •     Classification     •     Ordinal thresholds",ha="center",va="center",color="white",weight="bold")
    save("architecture")
if __name__=="__main__":
    compare()
    diagnostics()
    architecture()

