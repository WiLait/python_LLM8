from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return [json.loads(s) for s in path.read_text("utf8").splitlines() if s.strip()]


def load():
    docs = read(ROOT/"data/corpus.jsonl")
    assert len(set(d["chunk_id"] for d in docs)) == len(docs)
    for f in (ROOT/"data/documents").glob("*.txt"):
        assert f.read_text("utf8").strip() == "\n\n".join(r["text"] for r in docs if r["source"] == f.name)
    return docs


def split(docs,size,overlap):
    if not 0 <= overlap < size:
        raise ValueError("overlap")
    chunks = []
    for doc in sorted({d["doc_id"] for d in docs}):
        rows = [r for r in docs if r["doc_id"] == doc]
        if len({r["role"] for r in rows}) != 1:
            raise ValueError("Права на фрагменты различаются")
        text = "\n\n".join(r["text"] for r in rows)
        start = 0
        while start < len(text):
            end = min(start+size,len(text))
            if end < len(text):
                cut = text.rfind(" ",start+overlap+1,end)
                if cut > start: end = cut
            chunks.append(dict(rows[0],chunk_id=f"{doc}_{start}",text=text[start:end],start=start,end=end))
            if end==len(text): break
            start = end-overlap
    return chunks
