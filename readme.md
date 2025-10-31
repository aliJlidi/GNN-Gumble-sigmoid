# GNN-based Process Discovery

### A Gumbel-Sigmoid Fine-Tuning Approach for Enhanced Jaccard Performance

This repository contains the benchmark loader, runner, caching, and plotting utilities used in the paper:

> **Ali Jlidi**, **Prof. Dr. Kovács László**, **Rabab Benotsmane**
> *GNN-based Process Discovery: A Gumbel-Sigmoid Fine-Tuning Approach for Enhanced Jaccard Performance*
> University of Miskolc, Hungary

---

## Overview

A compact benchmark framework for process discovery with Graph Neural Networks (GNNs).
It loads event logs (XES or CSV), caches parsed traces, trains and fine-tunes your model using Gumbel-Sigmoid for Jaccard optimization, and visualizes discovered processes.

---

## Features

* Fast XES/CSV → trace conversion with caching
* Case-level data splitting
* Model reuse for training and evaluation
* Gumbel-Sigmoid fine-tuning to optimize Jaccard
* Threshold sweep for best F1 on validation
* Metrics: Precision, Recall, F1, Jaccard, Fitness, Simplicity
* Discovery plot (GT ∪ Pred)
* Benchmark bar charts and CSV output

---

## Requirements

```bash
pip install -U pm4py rustxes lxml
```

**Core dependencies**

* Python ≥ 3.10
* `pm4py`, `rustxes`, `lxml`, `pandas`, `numpy`, `matplotlib`, `networkx`
* `torch`, `pydot`, `graphviz` (optional for DOT layout)

---

## Folder Layout

```
/Datasets
    ├── RoadTrafficFineManagementProcess.xes
    ├── SepsisCasesEventLog.xes
    ├── BPIChallenge2017.xes
/outputs
    ├── benchmark_results.csv
    ├── benchmark_bar.pdf
    ├── process_<dataset>_pretty.png
```

---

## Usage

1. Mount Google Drive in Colab:

   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```

2. Set folders:

   ```python
   DATA_DIR = "/content/drive/MyDrive/Datasets"
   OUT_DIR  = f"{DATA_DIR}/outputs"
   ```

3. Paste or import your model functions before running:

   * `GATNet`, `LinkPredictor`
   * `build_hard_negatives`, `get_random_negatives`
   * `build_seq_features`, `df_from_traces`
   * `gumbel_jaccard_finetune`, `prfj`
   * `compute_graph_fitness`, `schema_simplicity`

4. Run the benchmark cell to load datasets, train, evaluate, and plot results.

---

## Datasets

| Name         | File                                 | Type | min_support |
| ------------ | ------------------------------------ | ---- | ----------- |
| TrafficFines | RoadTrafficFineManagementProcess.xes | XES  | 2           |
| SepsisCases  | SepsisCasesEventLog.xes              | XES  | 2           |
| BPI2017      | BPIChallenge2017.xes                 | XES  | 2           |

Subsampling can be set via `MAX_CASES` for speed.

---

## Outputs

* **benchmark_results.csv**
  Contains dataset metrics:
  `Dataset, Vocab, Prec, Recall, F1, Jaccard, Fitness(TEST), FullyFit%(TEST), CardosoLike, Simplicity, Thr, PredEdges, GTEdges`
* **benchmark_bar.pdf**
  Comparative F1 and Jaccard plot.
* **process_<dataset>_pretty.png**
  Discovery graphs with GT (red), Pred (blue), Common (green).

---

## Extending

Add your own dataset:

```python
DATASETS.append({
    "name": "MyLog",
    "path": f"{DATA_DIR}/MyLog.xes",
    "loader": "xes",
    "min_support": 2
})
```

---

## Notes

* Rebuild caches if few traces detected (`force_rebuild=True`).
* Missing Graphviz?

  ```bash
  apt install graphviz
  pip install pydot
  ```
* GPU recommended for Gumbel-Sigmoid fine-tuning.

---

## Citation

If you use this code or benchmark setup in your work, please cite:

```
@article{jlidi2025gnnprocessdiscovery,
  title={GNN-based Process Discovery: A Gumbel-Sigmoid Fine-Tuning Approach for Enhanced Jaccard Performance},
  author={Ali Jlidi and Kov{\'a}cs L{\'a}szl{\'o} and Rabab Benotsmane},
  year={2025},
  institution={University of Miskolc, Hungary},
  note={Institute of Information Technology and Institute of Automation and Info-Communication}
}
```

---

## License

This code is provided for academic and research use only.
Please respect dataset licenses and cite the authors if you build upon this work.
