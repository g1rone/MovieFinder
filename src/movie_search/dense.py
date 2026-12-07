import gc
import numpy as np
import torch
from torch.nn import functional as F
from .assets import PREFIX, read_jsonl


def clean_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class ExactMovies:
    def __init__(self, path, expected_ids):
        ids = [str(row["doc_id"]) for row in read_jsonl(path / "ids.jsonl")]
        self.movie_ids = sorted(expected_ids)
        positions = {}
        for i, doc_id in enumerate(self.movie_ids):
            positions[doc_id] = i
        self.positions_cpu = np.empty(len(ids), dtype=np.int64)
        for i, chunk_id in enumerate(ids):
            doc_id = str(chunk_id).rsplit(":", 1)[0]
            self.positions_cpu[i] = positions[doc_id]
        if len(np.unique(self.positions_cpu)) != len(self.movie_ids):
            raise ValueError("dense index is missing catalogue IDs")
        self.host = np.load(path / "vectors.npy", mmap_mode="r")
        if len(self.host) != len(self.positions_cpu):
            raise ValueError("vectors and IDs have different lengths")
        self.vectors = None
        self.positions = None
        free, _ = torch.cuda.mem_get_info()
        required = self.host.size * 2 + self.positions_cpu.nbytes
        if required + 1536 * 1024 ** 2 < free:
            try:
                self.vectors = torch.empty(self.host.shape, device="cuda", dtype=torch.float16)
                for start in range(0, len(self.host), 16384):
                    block = np.array(self.host[start:start + 16384], dtype=np.float16, copy=True)
                    self.vectors[start:start + len(block)].copy_(torch.from_numpy(block))
                self.positions = torch.tensor(self.positions_cpu, device="cuda")
            except torch.cuda.OutOfMemoryError:
                self.vectors = None
                self.positions = None
                clean_gpu()
        if self.vectors is None:
            self.mode = "cpu_exact_fp32"
        else:
            self.mode = "gpu_exact_fp16"
        print("dense index:", self.mode, "chunks:", len(self.host))

    @torch.inference_mode()
    def search(self, vector, depth):
        if self.vectors is not None:
            query = torch.as_tensor(vector, device="cuda", dtype=torch.float16)
            values = torch.mv(self.vectors, query).float()
            scores = torch.full((len(self.movie_ids),), -torch.inf, dtype=torch.float32, device="cuda")
            scores.scatter_reduce_(0, self.positions, values, reduce="amax", include_self=True)
            scores = scores.cpu().numpy()
        else:
            scores = np.full(len(self.movie_ids), -np.inf, dtype=np.float32)
            for start in range(0, len(self.host), 16384):
                values = self.host[start:start + 16384] @ vector
                np.maximum.at(scores, self.positions_cpu[start:start + len(values)], values)
        order = np.argsort(-scores, kind="stable")[:depth]
        ranking = []
        for i in order:
            ranking.append((self.movie_ids[i], float(scores[i])))
        return ranking

def last_embedding(model, inputs):
    hidden = model(**inputs, return_dict=True, use_cache=False).last_hidden_state
    mask = inputs["attention_mask"]
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).max(dim=1).values
    vectors = hidden[torch.arange(len(last), device=hidden.device), last]
    return F.normalize(vectors.float(), dim=-1)


class QueryEncoder:
    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @torch.inference_mode()
    def encode(self, texts, **kwargs):
        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
        return last_embedding(self.model, inputs).cpu().numpy()



def load_query_adapter(path, base_model, local_files_only=True):
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer
    model = AutoModel.from_pretrained(str(base_model), local_files_only=local_files_only, torch_dtype=torch.float16, attn_implementation="sdpa").cuda()
    model = PeftModel.from_pretrained(model, str(path), is_trainable=False).eval()
    return QueryEncoder(model, AutoTokenizer.from_pretrained(str(path), local_files_only=True))

