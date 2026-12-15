# MycoBrowser

A faceted browser with integrated search over 325 personal mushroom photos, built as the
final project for INFO 202 (Information Organization & Retrieval) at the School of
Information at UC Berkeley.

- **Live app:** https://mycobrowser.streamlit.app/
- **Repository:** https://github.com/lynn-linh/mycobrowser
- **Notebook in Colab:** [open it](https://colab.research.google.com/github/lynn-linh/mycobrowser/blob/main/notebooks/info202_final_clustering_dense_retrieval.ipynb)
- **Report:** [`report/WRITE-UP_FINAL.docx`](report/WRITE-UP_FINAL.docx)

## Submission contents

| Deliverable | Where |
|---|---|
| **Data**: the collection | [`images/`](images/) holds all 325 photos, `F001` to `F326` (there is no F062). Metadata for each photo (capture date, source, EXIF date) is in [`data/items.csv`](data/items.csv), and the BLIP captions are in [`data/captions_final.tsv`](data/captions_final.tsv). To get everything as one zip, use GitHub's **Code → Download ZIP**. |
| **Hand-classified sample**: ground truth | [`data/hand_labels.xlsx`](data/hand_labels.xlsx) (the working file) and [`data/hand_labels.csv`](data/hand_labels.csv) (the same labels as CSV). Facets: photo purpose, habitat/setting, edibility, life stage, art v science, species. |
| **Faceted browser code** | [`browser/`](browser/): see *Run the browser* below |
| **Classification / clustering code + output** | Notebook: [`notebooks/info202_final_clustering_dense_retrieval.ipynb`](notebooks/info202_final_clustering_dense_retrieval.ipynb) (the code; saved without outputs), with the [PDF export that includes the outputs](notebooks/info202_final_clustering_dense_retrieval%20-%20Colab.pdf). Output: [`browser/visual_clusters.tsv`](browser/visual_clusters.tsv) (each photo's k-means cluster, k=8), [`outputs/kmeans_cluster_summary.csv`](outputs/kmeans_cluster_summary.csv) (each cluster compared with the hand-built facets), [`outputs/siglip2_all_325.npy`](outputs/siglip2_all_325.npy) (SigLIP2 image embeddings), and [`outputs/figures/`](outputs/figures/) (Ward dendrogram and other figures). |
| **Supervised classifier** | [`notebooks/hw3_classification.ipynb`](notebooks/hw3_classification.ipynb) is the HW3 notebook, saved with its outputs: a logistic regression on SigLIP2 image embeddings that predicts photo purpose from the hand-labeled sample (72.5% cross-validated accuracy against a 52% majority baseline), with its confusion matrix and error analysis. It reads its data from Google Drive, so it is here to read rather than to rerun. The [Drive folder](https://drive.google.com/drive/folders/1ehft_UnKuPUW3vp_gUKzCw0gS5lkeqlt?usp=drive_link) is available on request. |
| **Retrieval system code** | BM25, dense (SigLIP2) and hybrid (RRF) are in the notebook (Part C) and in [`browser/app.py`](browser/app.py). [`browser/build_retrieval.py`](browser/build_retrieval.py) precomputes the dense scores the app uses. |
| **Query set** | [`retrieval/queries.tsv`](retrieval/queries.tsv) (18 queries) |
| **Relevance judgments** | [`retrieval/qrels.csv`](retrieval/qrels.csv) (386 judgments, columns `qid, query, photo_id, image, relevant, criterion`) |
| **Evaluation results** | [`retrieval/retrieval_overall.csv`](retrieval/retrieval_overall.csv) and [`retrieval/retrieval_per_query.csv`](retrieval/retrieval_per_query.csv) |
| **Written report** | [`report/`](report/) |

### Retrieval results (all 18 queries)

| System | P@5 | P@10 | MRR | MAP | nDCG@10 |
|---|---|---|---|---|---|
| BM25 (captions) | 0.333 | 0.317 | 0.536 | 0.237 | 0.345 |
| BM25 (+notes) | 0.600 | 0.572 | 0.784 | 0.513 | 0.603 |
| Dense (SigLIP2) | 0.789 | 0.722 | 0.870 | 0.656 | 0.790 |
| Hybrid (RRF) | **0.800** | **0.728** | **0.883** | **0.730** | 0.789 |

## Run the browser

The app is hosted on Streamlit Community Cloud (link above). To run it locally, from
the repository root:

```bash
pip install -r browser/requirements.txt
streamlit run browser/app.py
```

The app offers three search methods: keyword (BM25 over BLIP captions and notes), visual
(dense retrieval with SigLIP2 text-to-image embeddings) and hybrid (reciprocal rank
fusion of the two). Visual and hybrid search run on the fixed set of example queries,
because those query embeddings are precomputed. A "Visual cluster" facet groups the
photos by k-means on their image embeddings.

## Rebuild the derived files

- `python3 browser/build_browser.py` reads `data/hand_labels.xlsx`, `data/items.csv` and
  `data/captions_final.tsv`, and writes `browser/browser.tsv` and
  `browser/tags_hierarchy.tsv`, the facet data the app reads.
- `python3 browser/build_retrieval.py` writes `browser/dense_scores.tsv`,
  `browser/queries.tsv` and `browser/visual_clusters.tsv`, then checks them against the
  notebook's saved results in `outputs/` and `retrieval/`. It needs torch, transformers,
  scikit-learn and sentencepiece. The app itself doesn't.
- The notebook runs in Google Colab (use the link at the top). Its setup cell clones this
  repository, reads `images/`, `browser/browser.tsv`, `data/captions_final.tsv` and
  `retrieval/queries.tsv`, and starts from the saved judgments in `retrieval/qrels.csv`,
  so no uploads are needed. A GPU runtime is faster, but a CPU runtime works too. The
  original [Google Drive input folder](https://drive.google.com/drive/folders/1ehft_UnKuPUW3vp_gUKzCw0gS5lkeqlt?usp=drive_link) is available on request (use "Request access" on that page); set `USE_DRIVE = True` in
  the setup cell to use it.

## Repository layout

```
browser/     Streamlit app, facet data, build scripts, assets (fonts are SIL OFL)
images/      the 325 photos
data/        photo metadata, captions, hand labels (ground truth)
notebooks/   clustering + retrieval notebook (with PDF export), HW3 classifier notebook
outputs/     cluster summary, image embeddings, figures
retrieval/   queries, relevance judgments, evaluation results
report/      final write-up
```
