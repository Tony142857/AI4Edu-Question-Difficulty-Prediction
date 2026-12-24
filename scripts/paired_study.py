"""CPU replication for QDIFF. Run from the repository root after data preparation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import pandas as pd
from sklearn.metrics import roc_auc_score

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs',type=Path,default=Path("results/runs/paired"))
    parser.add_argument('--collect-only',action='store_true')
    args=parser.parse_args()
    out=Path("results/paired")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in (42,43,44):
        for model in ("bilstm","bilstm_attn"):
            folder=args.runs/f"{model}_{seed}"
            if not args.collect_only:
                subprocess.run([sys.executable,"train.py","--dataset","qdiff","--task","classification",
                                "--model",model,"--epochs","12","--batch_size","64","--device","cpu",
                                "--num_workers","0","--seed",str(seed),"--out_dir",str(folder)],
                               env=dict(os.environ,OMP_NUM_THREADS="3",MKL_NUM_THREADS="3"),check=True)
            m=json.loads((folder/"metrics.json").read_text(encoding="utf8"))
            pred=pd.read_csv(folder/"predictions_test.csv")
            auc=roc_auc_score(pred.y_true_class,pred[["prob_0","prob_1","prob_2"]],multi_class="ovr")
            rows.append(dict(seed=seed,model=model,epoch=m["best_epoch"],params=m["params"],
                             seconds=m["train_time_sec"],acc=m["test_metrics"]["accuracy"],
                             f1=m["test_metrics"]["macro_f1"],auc=auc,unseen_acc=m["test_metrics_unseen"]["accuracy"]))
            for file in ("predictions_test.csv","history.csv","metrics.json"):
                (out/f"{folder.name}_{file}").write_bytes((folder/file).read_bytes())
    df=pd.DataFrame(rows)
    df.to_csv(out/"paired.csv",index=False)
    print(df.round(4).to_string(index=False))
    print(df.groupby("model")[["acc","f1","auc","unseen_acc","seconds"]].agg(["mean","std"]).T.round(4))
if __name__=="__main__":
    main()

