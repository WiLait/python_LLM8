from llm import chat
from prompt import build_context,messages
import re


def ask(index, q, cfg):
    hits, search, rerank, first = index.retrieve(q["question"],cfg["k"],cfg["method"])
    context = build_context(hits)
    prompt = messages(q["question"],context)
    result = chat(prompt)
    answer = result["message"]["content"]
    cites = list(map(int,re.findall(r"\[S(\d+)\]",answer)))
    return dict(q,config=cfg["name"],k=cfg["k"],retrieved=hits,candidates=first,
                context_chars=len(context),prompt_chars=sum(len(m["content"]) for m in prompt),
                answer=answer,refs=cites,valid_refs=bool(cites) and all(1<=n<=len(hits) for n in cites),
                refusal="недостаточно информации" in answer.lower(),search_s=search,rerank_s=rerank,
                llm_s=result["seconds"],usage=result["usage"],finish=result["finish"])
