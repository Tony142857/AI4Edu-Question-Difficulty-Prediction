"""Whole-paper diagnostics. No uploaded question text is written to disk."""
from html import escape
import io
from pathlib import Path
import pandas as pd
import streamlit as st
import interface as ui

BANDS = ["简单", "中等", "困难"]
ROOT = Path(__file__).resolve().parent

def summarize(questions, preds, classes, target):
    if len(questions) != len(preds) or not preds or classes not in (3, 5):
        raise ValueError("需要非空、逐题对应的三级或五级预测。")
    levels = [int(p["level"]) for p in preds]
    if not all(0 <= i < classes for i in levels):
        raise ValueError("模型输出等级越界。")
    bands = [0,0,1,2,2] if classes == 5 else [0,1,2]
    data = pd.DataFrame({"题号": range(1,len(preds)+1), "题干":list(questions),
                         "难度值":[float(p["score"]) for p in preds],
                         "原始等级":[p["level_name_zh"] for p in preds],
                         "分组":[BANDS[bands[i]] for i in levels]})
    if not data["难度值"].between(0,1).all():
        raise ValueError("模型输出的难度值无效。")
    counts = data["分组"].value_counts().reindex(BANDS,fill_value=0)
    top = data.nlargest(5,"难度值",keep="first")
    desired = int(len(data)*target/100 + .5)
    delta = int(counts["困难"])-desired
    advice = f"按目标比例四舍五入，全卷约需 {desired} 道困难题。"
    if delta > 0:
        advice += f"当前多出 {delta} 道。可从高难度题中优先复核表述与选项，按相同知识点换入较易题。"
    elif delta < 0:
        advice += f"当前还差 {-delta} 道。可从较易题中选取对应知识点，换入需要多步推理的题目。"
    else:
        advice += "当前数量与目标一致。建议抽查临界题，确认知识点覆盖和实际作答时间。"
    return data, counts, top, advice

def printable(data, counts, top, advice, model, target, measure, mapping):
    distribution = "，".join(f"{k} {n} 题（{n/len(data):.1%}）" for k,n in counts.items())
    def table(rows):
        return rows.to_html(index=False,escape=True,border=0,float_format=lambda v:f"{v:.4f}")
    return f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>EduDiff 试卷分析</title>
    <style>body{{max-width:920px;margin:3em auto;font:16px/1.7 sans-serif;color:#204c40;padding:1em}}
    table{{border-collapse:collapse;width:100%}}td,th{{border-bottom:1px solid #ccd9d2;text-align:left;padding:7px;overflow-wrap:anywhere}}
    td:not(:nth-child(2)),th{{white-space:nowrap}}tr{{break-inside:avoid}}h2{{break-after:avoid}}</style>
    <h1>试卷难度分析</h1><p>{escape(model)}</p><p>共 {len(data)} 题，等权平均{measure}为 {data['难度值'].mean():.4f}。</p>
    <p>{distribution}</p><p>{mapping}</p><h2>困难题目标占比 {target}%</h2><p>{advice}</p>
    <p>预测仅供审题参考，实际难度取决于作答群体。并列时按原始题号排序。</p>
    <h2>优先复核的 {len(top)} 道题</h2>{table(top)}<h2>全卷明细</h2>{table(data)}</html>"""

def page(card, predictor):
    ui.heading("试卷分析","按题数统计难度分布，找出优先复核的题目。")
    if not card or predictor is None:
        st.warning("请选择可用的模型。")
        return
    ds = card["dataset"]
    if ds not in ("dtqdc","qdiff"):
        st.info("当前仅支持 DT-QDC 和 QDIFF。学段标签不能直接解释为试卷难度。")
        return
    reg = card["task"]=="regression"
    measure = "预计错误率" if reg else "归一化难度"
    mapping = ("按模型等级将 1、2 级归为简单，3 级归为中等，4、5 级归为困难。" if ds=="dtqdc"
               else "沿用科学题的简单、中等、困难三级。归一化分数不表示答错概率。")
    example=(ROOT/"docs"/f"paper_{ds}.csv").read_bytes()
    mode=st.radio("试题来源",["示例试卷","上传 CSV"],horizontal=True)
    raw=example
    if mode=="上传 CSV":
        st.download_button("下载当前领域的试卷模板",example,f"paper_{ds}.csv","text/csv",on_click="ignore")
        f=st.file_uploader("一行一题，必填 question 列，选项填入 options 列",type=["csv"],key="paper_"+ds)
        if f is None:
            return
        raw=f.getvalue()
    try:
        try:
            df=pd.read_csv(io.BytesIO(raw),encoding="utf-8-sig",nrows=5001,keep_default_na=False,dtype=str)
        except UnicodeDecodeError:
            df=pd.read_csv(io.BytesIO(raw),encoding="gb18030",nrows=5001,keep_default_na=False,dtype=str)
    except (ValueError,UnicodeError,pd.errors.ParserError):
        st.error("无法解析文件，请检查 CSV 格式和编码。")
        return
    if "question" not in df or not 1<=len(df)<=5000 or df.question.str.strip().eq("").any():
        st.error("整卷须有 1 至 5,000 道题，question 列的题干均不能为空。")
        return
    if df.question.str.strip().duplicated().any():
        st.warning("检测到重复题干，仍按原始行数逐题统计。")
    if "o" in card["input_mode"] and ("options" not in df or df.options.str.strip().eq("").any()):
        st.warning("有题目缺少选项，预测结果可能受影响。")
    with st.expander(f"查看试卷原文（{len(df)} 题）"):
        st.dataframe(df,hide_index=True,width="stretch")
    target=st.slider("困难题目标占比（默认 20% 仅作示例）",0,100,20,5,format="%d%%")
    batch_key=(raw,card["_artifact_path"],Path(card["_artifact_path"]).stat().st_mtime_ns)
    if st.session_state.get("paper_input")!=batch_key:
        st.session_state.pop("paper_result",None)
        st.session_state.pop("paper_input",None)
    if mode=="上传 CSV" and "paper_result" not in st.session_state and not st.button("分析整卷",type="primary"):
        return
    if "paper_result" not in st.session_state:
        def values(col):
            return df[col].tolist() if col in df else [""]*len(df)
        with st.spinner("逐题预测中"):
            pred=predictor.predict_components(values("question"),values("options"),values("context"),batch_size=32)
        st.session_state.paper_result=[{k:r[k] for k in ("level","score","level_name_zh")} for r in pred]
        st.session_state.paper_input=batch_key
    data,counts,top,advice=summarize(df.question,st.session_state.paper_result,len(predictor.class_names_zh),target)
    avg=data["难度值"].mean()
    ui.metrics([("题数",len(df)),("平均"+measure,f"{avg:.1%}" if reg else f"{avg:.3f}"),("困难题占比",f"{counts.iloc[2]/len(df):.1%}")])
    a,b=st.columns(2,gap="large")
    with a:
        st.subheader("难度分布")
        ui.probabilities([f"{name} {n}题" for name,n in counts.items()],counts/len(df))
    with b:
        st.subheader("组卷建议")
        st.write(advice)
    st.caption(mapping+" 每题权重相同。")
    st.subheader(f"难度最高的 {len(top)} 道题")
    st.dataframe(top,hide_index=True,width="stretch",column_config={"难度值":st.column_config.NumberColumn(format="%.4f")})
    with st.expander("查看所有题目的预测"):
        st.dataframe(data,hide_index=True,width="stretch")
    label=f"{ds.upper()} / {card['model']} / {card['task']} / seed {card['seed']}"
    html=printable(data,counts,top,advice,label,target,measure,mapping)
    st.download_button("下载整卷分析报告", html.encode("utf8"), "EduDiff-paper.html","text/html",type="primary",on_click="ignore")
    st.caption("下载后可在浏览器中打开，通过打印保存为 PDF。")

