"""Локальный вывод E5. Загрузка файлов модели не передаёт тексты."""
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen
import os
import numpy as np
from tokenizers import Tokenizer
import onnxruntime as ort

REV = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL = "intfloat/multilingual-e5-small"
FILES = {"model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
         "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"}


def weights(name):
    root = Path(__file__).resolve().parents[1]
    shared = root.parent / "python_LLM7" / ".e5"
    local = root / ".e5"
    default = shared if all((shared / key).is_file() for key in FILES) else local
    folder = Path(os.getenv("E5_DIR") or default)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / name
    temp = file.with_suffix(".part")
    if not file.exists():
        url = f"https://huggingface.co/{MODEL}/resolve/{REV}/onnx/{name}"
        with urlopen(url, timeout=90) as src, temp.open("wb") as target:
            while block := src.read(1048576):
                target.write(block)
    path = file if file.exists() else temp
    digest = sha256()
    with path.open("rb") as source:
        while block := source.read(1048576):
            digest.update(block)
    if digest.hexdigest() != FILES[name]:
        raise ValueError(f"Ошибка SHA-256: {path}")
    if path == temp:
        temp.replace(file)
    return str(file)


class E5:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(weights("tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=512)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        config = ort.SessionOptions()
        config.intra_op_num_threads = 4
        self.session = ort.InferenceSession(weights("model.onnx"), config, providers=["CPUExecutionProvider"])

    def encode(self, texts, normalize):
        batches = []
        for start in range(0, len(texts), 8):
            items = self.tokenizer.encode_batch(texts[start:start + 8])
            ids = np.asarray([i.ids for i in items], dtype=np.int64)
            mask = np.asarray([i.attention_mask for i in items], dtype=np.int64)
            data = dict(input_ids=ids, attention_mask=mask, token_type_ids=np.zeros_like(ids))
            hidden = self.session.run(None, {v.name: data[v.name] for v in self.session.get_inputs()})[0]
            m = mask[..., None].astype(np.float32)
            batches.append((hidden * m).sum(1) / m.sum(1))
        vectors = np.vstack(batches)
        if normalize:
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors
