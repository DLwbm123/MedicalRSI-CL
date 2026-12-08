import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from common import BENCHES, UP, stage, rows
from support import digest, write


def csvfile(path, data):
    with Path(path).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)


def bounds(x,n):
    return (0 if x==0 else beta.ppf(.0125,x,n-x+1),
            1 if x==n else beta.ppf(.9875,x+1,n-x))


def summary(rr,gain):
    count=collections.Counter((r["before"],r["after"]) for r in rr if None not in (r["before"],r["after"]))
    a,b,c,d=[count[k] for k in ((1,1),(1,0),(0,1),(0,0))]
    n=a+b+c+d
    up,down=(c,b) if gain else (b,c)
    sign=1 if gain else -1
    m=len(rr)-n
    out=dict(a=a,b=b,c=c,d=d,N=n,total=len(rr),missing=m,net_cases=up-down,
             estimate=(up-down)/n if n else None,losing_old=b/(a+b) if a+b else None,
             improving_failures=c/(c+d) if c+d else None,churn=(b+c)/n if n else None,
             missing_bounds=[(up-down-m)/len(rr),(up-down+m)/len(rr)])
    if n:
        l1,u1=bounds(up,n)
        l2,u2=bounds(down,n)
        out["ci95"]=[max(-1,l1-u2),min(1,u1-l2)]
        clusters=collections.defaultdict(list)
        for r in rr:
            if None not in (r["before"],r["after"]):
                clusters[r["patient"]].append(sign*(r["after"]-r["before"]))
        ps=list(clusters.values())
        rng=np.random.default_rng(20261209)
        ix=rng.integers(0,len(ps),(10000,len(ps)))
        sums=np.array([sum(q) for q in ps]); sizes=np.array([len(q) for q in ps])
        out["patient_bootstrap95"]=np.quantile(sums[ix].sum(1)/sizes[ix].sum(1),[.025,.975]).tolist()
    return out


def main():
    done=json.loads(Path("train_finished.json").read_text())
    assert done["closed"] and done["protocol_hash"]==digest("protocol.lock.json")
    patients={}
    for b,v in BENCHES.items():
        for row in json.loads((UP/v/"tasks.json").read_text()):
            uid=b+"/"+row["id"]
            patient=row.get("eval_MRN") or uid
            patients[uid]=hashlib.sha256(("pilot|"+str(patient)).encode()).hexdigest()[:18]
    cells={}
    case_rows=[]
    workflow_rows=[]
    for cp in ("C0","C1","C2"):
        for n in (1,2):
            d=Path("sealed_eval")/cp/f"T{n}"
            if not d.is_dir() and (cp,n)==("C0",2):
                continue
            expected={r["uid"] for r in rows(stage(n)/"evaluation/current.jsonl")}
            manifest=json.loads((d/"manifest.json").read_text())
            cell={}
            for filename,h in manifest["outputs"].items():
                p=d/filename
                assert digest(p)==h
                r=json.loads(p.read_text())
                rr=r.pop("attempts"); last=rr[-1]
                r.update(patient=patients[r["uid"]],attempt_count=len(rr),error=last.get("error"),status=last.get("status"),
                         seconds=sum(x.get("seconds",0) for x in rr),tokens=sum(x.get("completion_tokens",0) for x in rr),
                         harness=last.get("harness",[]),tool_calls=sum(m["role"]=="agent" and (m.get("content") or "").startswith(("GET","POST")) for x in rr for m in x.get("history",[])))
                case_rows.append(r)
                cell[r["uid"]]=r
            assert set(cell)==expected
            cells[cp,n]=cell
    Path("case_results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in case_rows))
    details={}; paired=[]
    cases_by_effect={}
    for name,left,right,n in (("G1","C0","C1",1),("G2","C1","C2",2),("F1","C1","C2",1),("FWT","C0","C1",2)):
        if (left,n) not in cells:
            continue
        rr=[]
        for uid,a in cells[left,n].items():
            b=cells[right,n][uid]
            triple=[cells[q,1][uid]["outcome"] for q in ("C0","C1","C2")] if name=="F1" else []
            rr.append(dict(effect=name,uid=uid,workflow=a["workflow"],patient=a["patient"],before=a["outcome"],after=b["outcome"],
                           before_status=a["classification"],after_status=b["classification"],
                           common_valid=None not in (a["outcome"],b["outcome"]),
                           acquired_lost=int(triple==[0,1,0]) if triple and None not in triple else None))
        gain=name!="F1"; paired+=rr
        stats=summary(rr,gain)
        by={}
        for w in sorted({r["workflow"] for r in rr}):
            group=[r for r in rr if r["workflow"]==w]
            sw=summary(group,gain); by[w]=sw
            errors={f"{side}_{cl}":sum(r[side+"_status"]==cl for r in group) for side in ("before","after") for cl in ("infrastructure","timeout")}
            workflow_rows.append(dict(effect=name,workflow=w,**sw,**errors))
        stats["per_workflow"]=by
        stats["macro"]=np.mean([w["estimate"] for w in by.values() if w["N"]]).item() if stats["N"] else None
        stats["leave_one_workflow_out"]={w:summary([r for r in rr if r["workflow"]!=w],gain)["estimate"] for w in by}
        details[name]=stats
    csvfile("paired_results.csv",paired)
    csvfile("workflow_results.csv",workflow_rows)
    triple=[tuple(cells[q,1][uid]["outcome"] for q in ("C0","C1","C2")) for uid in cells["C0",1]]
    learned=[x for x in triple if None not in x and x[:2]==(0,1)]
    f=details["F1"]; g=details["G2"]
    retention=f["net_cases"]>=3 or f["b"]>=6 or any(w["net_cases"]>=2 for w in f["per_workflow"].values())
    acquisition=g["net_cases"]>=3
    acts=[json.loads(p.read_text()) for p in sorted(Path("receipts").glob("round*.json"))]
    missing=any(details[x]["N"]<60 for x in ("G1","G2","F1"))
    if missing:
        decision="先检查缺失配对的最坏／最好范围及基础设施错误，然后判断是否需要补一次验证。"
    elif acquisition and retention:
        decision="优先从同一 C1 复验一次 S2，使用预设的第二个种子；先从已有记录核对旧工作流实际使用的技能。"
    elif not acquisition:
        decision="优先核查 S2 学前可提升空间、有效更新及工作流异质性。现有证据不足以把低遗忘解释为稳定保持。"
    elif retention:
        decision="旧能力出现病例变化，须结合新能力学习量解释。"
    else:
        decision="此短程中没有触发预注册的保持问题筛查；暂缓投入以遗忘为核心的复杂方法。"
    write("statistics.json",{"effects":details,"triple_valid":sum(None not in x for x in triple),"acquired":len(learned),
                           "lost_of_acquired":sum(x[2]==0 for x in learned),"G2_improved_workflows":sum(v["net_cases"]>0 for v in g["per_workflow"].values()),
                           "screen_acquisition":acquisition,"screen_retention":retention})
    lines=["# 两阶段预实验",f"S1 净增加 {details['G1']['net_cases']} 例，S2 净增加 {g['net_cases']} 例。旧任务成功转失败 {f['b']} 例，失败转成功 {f['c']} 例，共同有效 {f['N']} 例。S1 新获得的 {len(learned)} 个三时点有效成功中，S2 后丢失 {sum(x[2]==0 for x in learned)} 个。",decision,"","|检查点|测试集|成功|有效|预定|","|---|---|---:|---:|---:|"]
    for (cp,n),cell in cells.items():
        values=[r["outcome"] for r in cell.values() if r["outcome"] is not None]
        lines.append(f"|{cp}|T{n}|{sum(values)}|{len(values)}|60|")
    lines+=["","## 配对结果",""]
    for name,s in details.items():
        lines.append(f"- {name}：b={s['b']}，c={s['c']}，N={s['N']}，变化 {s['estimate']}，保守配对 95% 区间 {s.get('ci95')}，患者聚类敏感区间 {s.get('patient_bootstrap95')}。")
    lines+=["","## 训练剂量与范围","",f"每阶段 {done['k']} 轮。每轮实际优化步数 {[r['actual_steps'] for r in acts]}；参数变化 L2 为 {[r['numeric_delta_l2'] for r in acts]}。","单种子、固定顺序、每阶段六个工作流。完整分母、工作流集中程度、留一工作流分析、错误分类及允许的缺失范围见同目录统计文件。患者重采样不估计跨训练种子方差。"]
    Path("pilot_report.md").write_text("\n\n".join(lines)+"\n")

if __name__=="__main__":
    main()
