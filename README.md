# MycoBrowser

A faceted browser with integrated search over 325 mushroom photos, built in Streamlit
for INFO 202 (Information Organization & Retrieval) at the School of Information at UC Berkeley.

Three search methods: keyword (BM25 over BLIP captions and notes), visual (dense
retrieval with SigLIP2 text-to-image embeddings) and hybrid (reciprocal rank fusion of
the two). Visual and hybrid run on a fixed set of example queries whose embeddings are
precomputed. A "Visual cluster" facet groups the photos by k-means on their image
embeddings.

## Run locally

From this folder:

```bash
pip install -r browser/requirements.txt
streamlit run browser/app.py
```

## Layout

- `browser/app.py`: the Streamlit app
- `browser/browser.tsv`, `browser/tags_hierarchy.tsv`: facet data (written by `browser/build_browser.py`)
- `browser/dense_scores.tsv`, `browser/queries.tsv`, `browser/visual_clusters.tsv`: SigLIP2 similarity
  of every photo to the example queries, and the k-means visual clusters (written by
  `browser/build_retrieval.py`, which needs torch and transformers; the app itself doesn't)
- `browser/assets/`: logo, favicon and fonts (IBM Plex Mono and Chivo, SIL Open Font License)
- `images/`: the photos
- `.streamlit/config.toml`: theme

## Deploy

Hosted on Streamlit Community Cloud from this repo, with `browser/app.py` as the main file.
