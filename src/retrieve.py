from time import perf_counter
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from llm import chat


def ranks(scores):
    return np.argsort(np.argsort(-scores, kind="stable"), kind="stable")+1


class Index:
    def __init__(self, docs, model, role="staff"):
        self.docs = [d for d in docs if d["role"] in ("public",role)]
        self.model = model
        if not self.docs:
            return
        texts = [d["text"] for d in self.docs]
        self.matrix = model.encode(["passage: "+s for s in texts], True)
        self.tfidf = TfidfVectorizer()
        self.sparse = self.tfidf.fit_transform(texts)

    def retrieve(self, question, k, method="dense"):
        t = perf_counter()
        if not self.docs:
            return [],0,0,[]
        q = self.model.encode(["query: "+question],True)[0]
        scores = self.matrix @ q
        if method=="rrf":
            lex = (self.sparse @ self.tfidf.transform([question]).T).toarray().ravel()
            scores = 1/(60+ranks(scores)) + 1/(60+ranks(lex))
        order = np.argsort(-scores,kind="stable")
        rows = [dict(self.docs[i],score=round(float(scores[i]),6)) for i in order]
        first = [d["chunk_id"] for d in rows[:12]]
        elapsed = perf_counter()-t
        rerank = 0
        if method=="qwen":
            t = perf_counter()
            top = rows[:12]
            for r in top:
                msg = [dict(role="system",content="Оцени, насколько текст отвечает на вопрос. Только цифра: 0 нет связи, 1 похожая тема, 2 частично, 3 прямой ответ."),
                       dict(role="user",content=question+"\nТекст: "+r["text"])]
                val = chat(msg,limit=3)["message"]["content"].strip()
                r["grade"] = int(val) if val in ("0","1","2","3") else -1
            rows = sorted(top,key=lambda r:-r["grade"])
            rerank = perf_counter()-t
        return rows[:k],round(elapsed,6),round(rerank,5),first
