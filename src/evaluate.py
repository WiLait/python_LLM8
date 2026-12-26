from ingest import ROOT,load,read,split
from e5 import E5
from retrieve import Index
from rag import ask
from pathlib import Path
import json, csv, sys
from statistics import mean

OUT = ROOT / "results"


def metrics(r,lab):
    field = "doc_id" if lab==9 else "chunk_id"
    gold = set(r["gold_docs" if lab==9 else "gold_chunks"])
    ids = list(dict.fromkeys(d[field] for d in r["retrieved"]))
    if gold:
        r["recall"] = len(gold.intersection(ids))/len(gold)
        r["rr"] = next((1/i for i,d in enumerate(ids,1) if d in gold),0)
        r["hit"] = int(bool(r["rr"]))
    r["unique_docs"] = len({d["doc_id"] for d in r["retrieved"]})
    return r


def table(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    summary=[]
    for name in dict.fromkeys(r["config"] for r in rows):
        a=[r for r in rows if r["config"]==name]
        def avg(field):
            return round(mean(r[field] for r in a if field in r),5)
        entry=dict(config=name, chunks=a[0]["chunks"], n=len(a))
        for key in ["hit","recall","rr","context_chars","prompt_chars","unique_docs","search_s","rerank_s","llm_s"]:
            entry[key]=avg(key)
        entry["refusal_rate"]=round(mean(r["refusal"] for r in a if not r["gold_docs"]),4)
        summary.append(entry)
    table(OUT/"summary.csv",summary)
    print(*summary,sep="\n")


def run(lab):
    OUT.mkdir(exist_ok=True)
    file=OUT/("runs.jsonl" if lab==8 else "search_runs.jsonl")
    if "--ask" in sys.argv:
        question=sys.argv[sys.argv.index("--ask")+1]
        docs=load()
        if lab==9:
            docs=split(docs,600,100)
        print(json.dumps(ask(Index(docs,E5()),{"question":question},{"name":"interactive","k":4,"method":"dense"}),ensure_ascii=False,indent=2))
        return
    if "--run" not in sys.argv and "--resume" not in sys.argv:
        return summarize(read(file))
    qs = read(ROOT/"data/questions.jsonl")
    data = load()
    cfgs = ([dict(name=f"k{k}",k=k,method="dense") for k in (2,4,8)] if lab==8 else
            json.loads((ROOT/"configs/experiments.json").read_text("utf8")))
    model=E5()
    done=read(file) if "--resume" in sys.argv and file.exists() else []
    ids={(r["config"],r["id"]) for r in done}
    with file.open("a" if done else "w",encoding="utf8") as f:
        for cfg in cfgs:
            docs=data if lab==8 else split(data,cfg["size"],cfg["overlap"])
            index=Index(docs,model)
            for q in qs:
                if (cfg["name"],q["id"]) in ids: continue
                row=metrics(ask(index,q,cfg),lab)
                row["chunks"]=len(docs)
                f.write(json.dumps(row,ensure_ascii=False)+"\n")
                f.flush()
                print(cfg["name"],q["id"],flush=True)
    summarize(read(file))
