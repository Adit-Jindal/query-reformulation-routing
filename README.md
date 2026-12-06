# When Does Query Reformulation Help? Headroom, Noise, and a Negative Result for Cheap Routing

Can a router pick, **per query**, the best way to reformulate it (do nothing, pseudo-relevance feedback, LLM-written passages, decomposition) for a frozen retriever, and is that better than always applying one good action?

Offline study over 1,370 queries from five BEIR collections; every action was run with three LLM seeds and cached, so all routers are evaluated from stored runs.

**Full write-up:** [`docs/Adit_Jindal_Final_Report.pdf`](docs/Adit_Jindal_Final_Report.pdf) (BM25 study)

---

## Key findings (BM25, nDCG@10)

| # | Finding | Evidence |
|---|---------|----------|
| 1 | **Headroom is large and mostly real.** A noise-corrected (cross-fitted) oracle beats "do nothing" by **+0.103**. About 90% of the variance in per-query gain is true heterogeneity, not LLM sampling noise. | Report Tables 1, 4 |
| 2 | **One fixed action wins everywhere.** Query2doc is best on all five collections (0.405 vs 0.362 for no reformulation). RRF fusion of actions does not beat it. | Tables 2, 3, 6 |
| 3 | **Routers on cheap pre-LLM features learn nothing usable.** Real vs shuffled-feature routers differ by at most 0.0004, and the best router is slightly *worse* than always-Query2doc. | Tables 7, 8 |
| 4 | **"% of oracle gap recovered" is misleading.** Up to 92% is reached simply by always acting; report it only next to a no-feature and a shuffled-feature control. | Section 3.2 |

> Limitations: one 8B generator, three seeds, two collections with ~50 queries each, incomplete judgments on TREC-COVID and Touché. The dense-retriever results showed similar trends with no significant gains; the report covers BM25 only.

## Setup in one paragraph

- **Actions:** `a0` (no reformulation), `prf` (RM3-style), `query2doc`, `hyde`, `decomp` (2-4 sub-questions, RRF k=60).
- **Retrievers:** BM25 (`bm25s`) and a dense retriever (`sentence-transformers`).
- **LLM:** Qwen3-8B via Ollama, temperature 0.7, seeds 0/1/2.
- **Data:** SciFact, TREC-COVID, NFCorpus, FiQA, Touché-2020 (BEIR).
- **Router:** a three-node decision tree (go/no-go, PRF vs LLM, which LLM action) trained on 34 pre-LLM query features; protocols are within-dataset CV and leave-one-dataset-out.
- **Statistics:** paired bootstrap over queries, Wilcoxon, Cohen's dz, Holm correction; shuffled-feature null controls.

## Repository layout

```
run_dataset.py        # run all actions on ONE dataset -> store/<dataset>/ (see run_dataset_README.md)
routing.py            # hierarchical router + cross-fitted oracle
run_router.py         # run the 3 router iterations, write iteration logs
rrf_baseline.py       # RRF fusion baselines over cached BM25 runs
stats_lib.py          # bootstrap / Wilcoxon / Holm / random-effects helpers (+ test_stats_lib.py)
analysis_A.py         # A: per-dataset headroom and action gains
analysis_B.py         # B: query-type analysis (exploratory)
analysis_C.py         # C: where the router helps or hurts
analysis_D.py         # D: confirmatory statistics and final tables
export_*.py           # per-query CSV exports used by the report's tests
tour_store.py         # follow one query through everything stored
results/              # figures, LaTeX tables, summaries, iteration logs
docs/                 # proposal, mid-term and final reports, project brief
```

## Data: precomputed stores (skip the slow LLM step)

Generating the stores (costs, metrics, features, qrels, queries) takes many LLM calls. The finished stores are attached to the **[latest release](https://github.com/Adit-Jindal/query-reformulation-routing/releases/latest)**, one zip per dataset:

| Dataset | Queries | Release file |
|---------|---------|--------------|
| SciFact | 300 | `scifact.zip` |
| TREC-COVID | 50 | `trec-covid.zip` |
| NFCorpus | 323 | `nfcorpus.zip` |
| FiQA | 648 | `fiqa.zip` |
| Touché-2020 | 49 | `webis-touche2020.zip` |
| SciFact, 10-query dry run | 10 | `scifact__limit10.zip` (for a quick smoke test) |

Unzip each so that you end up with `store/<dataset>/` (e.g. `store/scifact/manifest.json`). Each store holds the generated texts, top-100 runs, per-query metrics, costs and routing features (layout in [`run_dataset_README.md`](run_dataset_README.md)). You can then go straight to steps 2 and 3 below.

```python
from run_dataset import Store
s = Store("store/scifact")
s.gain_matrix("ndcg10", "bm25")   # tau_a(q) = metric(a) - metric(a0), per query
```

## Reproducing

```bash
pip install -r requirements.txt

# 1. (Optional, slow) regenerate a store yourself. Needs Ollama running with your model pulled.
python run_dataset.py --dataset scifact --model <ollama-tag> --limit 10 --workers 3   # dry run
python run_dataset.py --dataset scifact --model <ollama-tag> --workers 3              # full, resumable

# 2. Routers and baselines (no LLM calls)
python run_router.py --stores store/scifact store/trec-covid store/nfcorpus store/fiqa store/webis-touche2020 \
       --retriever bm25 --iteration all --protocol both --model ridge --out results/router_bm25

# 3. Analyses
python analysis_A.py --stores store/scifact store/trec-covid store/nfcorpus store/fiqa store/webis-touche2020 --out results/analysis/A_per_dataset
python analysis_B.py --stores store/scifact store/trec-covid store/nfcorpus store/fiqa store/webis-touche2020 --retrievers bm25 dense --out results/analysis/B_query_types
python analysis_D.py --stores store/scifact store/trec-covid store/nfcorpus store/fiqa store/webis-touche2020
```

Everything after the `generate` stage is cheap and deterministic. Flags and store format: [`run_dataset_README.md`](run_dataset_README.md).

Tests: `python -m unittest test_stats_lib -v`

## Results folder

| Folder | Contents |
|--------|----------|
| `results/analysis/A_per_dataset` | action gains, help/harm rates, win share, headroom, cost |
| `results/analysis/B_query_types` | query-type regressions, heatmaps, tree rules |
| `results/analysis/C_router_where` | router vs constant, calibration, null controls |
| `results/analysis/D_stats` | confirmatory tests (primary and confirmation routers) |
| `results/router_bm25`, `results/router_dense` | router iteration logs |
