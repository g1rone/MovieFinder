import numpy as np
import torch
from text_preprocessing import tokenize


def query_document(query, movie):
    title, text = movie
    words = text.split()
    query_terms = set(tokenize(query))
    best = words[:220]
    best_score = -1
    for start in range(0, max(1, len(words)), 160):
        passage = words[start:start + 220]
        score = len(query_terms & set(tokenize(" ".join(passage))))
        if score > best_score:
            best = passage
            best_score = score
    return title + ". " + " ".join(best)


@torch.inference_mode()
def cross_rerank(query, base, cross, tokenizer, depth, weight, all_text):
    head = base[:depth]
    if not head:
        return base
    docs = [query_document(query, all_text[str(doc_id)]) for doc_id, _ in head]
    scores = []
    for start in range(0, len(docs), 32):
        batch = docs[start:start + 32]
        inputs = tokenizer([query] * len(batch), batch, padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
        scores.extend(cross(**inputs).logits.flatten().float().cpu().tolist())
    order = np.argsort(-np.asarray(scores), kind="stable")
    positions = np.empty(len(order), dtype=np.int32)
    positions[order] = np.arange(1, len(order) + 1)
    mixed = []
    for i, (doc_id, _) in enumerate(head):
        score = (1-weight)/(15+i+1) + weight/(15+positions[i])
        mixed.append((doc_id, float(score)))
    mixed.sort(key=lambda item: (-item[1], item[0]))
    return mixed + list(base[len(head):])

