"""Precompute the dense-retrieval scores and visual clusters MycoBrowser reads.

Run from the Final Project folder, in an environment with torch, transformers,
scikit-learn and sentencepiece (the web app itself doesn't need any of them):
    python3 browser/build_retrieval.py

Reproduces Parts A-C of notebooks/info202_final_clustering_dense_retrieval.ipynb on this
machine (same model, prompt, normalization and k-means settings) and writes:
    browser/dense_scores.tsv     cosine similarity of every photo to each
                                 query in queries.tsv (one column per qid)
    browser/queries.tsv          the query set (qid, query, type)
    browser/visual_clusters.tsv  each photo's k-means cluster (k=8)
It then checks the results against the notebook's saved outputs
(outputs/kmeans_cluster_summary.csv cluster sizes, retrieval/retrieval_overall.csv
with retrieval/qrels.csv).
"""
import math
import os
import re
from collections import Counter

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.cluster import KMeans
from transformers import AutoModel, AutoProcessor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RANDOM_STATE = 0
K = 8
MODEL_NAME = "google/siglip2-base-patch16-224"
QUERY_PROMPT = "a photo of {}"

df = pd.read_csv(os.path.join(HERE, "browser.tsv"), sep="\t", dtype=str).fillna("")
df["photo_id"] = df["image"].str.replace(r"\.\w+$", "", regex=True)
queries = pd.read_csv(os.path.join(ROOT, "retrieval", "queries.tsv"), sep="\t", dtype=str)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
proc = AutoProcessor.from_pretrained(MODEL_NAME)


def _features(f):
    return f if torch.is_tensor(f) else f.pooler_output


def embed_images(paths, batch_size=16):
    out = []
    for i in range(0, len(paths), batch_size):
        ims = [Image.open(p).convert("RGB") for p in paths[i:i + batch_size]]
        inputs = proc(images=ims, return_tensors="pt").to(device)
        with torch.no_grad():
            f = _features(model.get_image_features(**inputs))
        out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
    return np.vstack(out)


def embed_texts(texts):
    inputs = proc(text=[t.lower() for t in texts], padding="max_length", max_length=64,
                  truncation=True, return_tensors="pt").to(device)
    with torch.no_grad():
        f = _features(model.get_text_features(**inputs))
    return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()


cache = os.path.join(ROOT, "outputs", f"siglip2_all_{len(df)}.npy")
if os.path.exists(cache):
    E = np.load(cache)
else:
    E = embed_images([os.path.join(ROOT, "images", n) for n in df.image])
    np.save(cache, E)
print("image embeddings", E.shape)

# ---- clusters
km = KMeans(n_clusters=K, n_init=50, random_state=RANDOM_STATE).fit(E)
df["cluster"] = km.labels_
df[["image", "cluster"]].to_csv(os.path.join(HERE, "visual_clusters.tsv"), sep="\t", index=False)
sizes = df.cluster.value_counts().sort_index().tolist()
summary = os.path.join(ROOT, "outputs", "kmeans_cluster_summary.csv")
if os.path.exists(summary):
    want = pd.read_csv(summary)["n"].tolist()
    print("cluster sizes", sizes, "notebook", want, "MATCH" if sizes == want else "DIFFERENT")

# ---- dense scores
Q = embed_texts([QUERY_PROMPT.format(q) for q in queries["query"]])
DENSE = Q @ E.T
out = pd.DataFrame({"image": df.image})
for qi, qid in enumerate(queries.qid):
    out[qid] = np.round(DENSE[qi], 5)
out.to_csv(os.path.join(HERE, "dense_scores.tsv"), sep="\t", index=False)
queries.to_csv(os.path.join(HERE, "queries.tsv"), sep="\t", index=False)
print("wrote dense_scores.tsv, queries.tsv, visual_clusters.tsv")

# ---- check against the notebook's evaluation
qrels_file = os.path.join(ROOT, "retrieval", "qrels.csv")
if os.path.exists(qrels_file):
    TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
    tok = lambda t: TOKEN_RE.findall(str(t).lower())

    def bm25(texts, q, k1=1.2, b=0.75):
        docs = [Counter(tok(t)) for t in texts]
        lens = np.array([sum(d.values()) for d in docs], float)
        avg, dfc, n = lens.mean(), Counter(w for d in docs for w in d), len(docs)
        s = np.zeros(n)
        for w in set(tok(q)):
            if w in dfc:
                idf = math.log(n / dfc[w])
                for i, d in enumerate(docs):
                    tf = d.get(w, 0)
                    if tf:
                        s[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[i] / avg))
        return s

    def rank(s, pos=False):
        o = np.argsort(-s, kind="stable")
        return o[s[o] > 0] if pos else o

    def rrf(*rs, k=60):
        s = np.zeros(len(df))
        for r in rs:
            s[r] += 1.0 / (k + np.arange(1, len(r) + 1))
        return rank(s, True)

    qrels = pd.read_csv(qrels_file, dtype=str).fillna("")
    qrels = qrels[qrels.relevant.str.strip() != ""]
    REL = {q: dict(zip(g.photo_id, g.relevant.astype(float).astype(int))) for q, g in qrels.groupby("qid")}

    def ap(r, rels):
        hits = total = 0
        for k, i in enumerate(r, 1):
            if rels.get(df.photo_id.iloc[i], 0) > 0:
                hits += 1
                total += hits / k
        n = sum(v > 0 for v in rels.values())
        return total / n if n else np.nan

    notes = (df.caption + " " + df.notes + " " + df.species).tolist()
    res = {"BM25 (captions)": [], "BM25 (+notes)": [], "Dense (SigLIP2)": [], "Hybrid (RRF)": []}
    for qi, q in enumerate(queries.itertuples()):
        if q.qid not in REL:
            continue
        rc, rn, rd = rank(bm25(df.caption, q.query), True), rank(bm25(notes, q.query), True), rank(DENSE[qi])
        for name, r in zip(res, [rc, rn, rd, rrf(rn, rd)]):
            res[name].append(ap(r, REL[q.qid]))
    want = pd.read_csv(os.path.join(ROOT, "retrieval", "retrieval_overall.csv")).set_index("system")["MAP"]
    for name, v in res.items():
        print(f"MAP {name:18s} here {np.nanmean(v):.4f}   notebook {want.get(name, float('nan')):.4f}")
