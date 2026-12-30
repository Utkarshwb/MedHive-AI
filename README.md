<img src="./assets/medhive.svg" width="100%" alt="MedHive AI · Personalised federated learning for tumour tissue classification" />

<p align="center">
  <strong>MP-06.2 · Federated Learning Across Simulated Hospitals</strong><br/>
  Sanjivani University, Kopargaon · School of Engineering and Technology<br/>
  Department of Artificial Intelligence and Data Science · Third Year B.Tech. · 2026–27
</p>

<p align="center">
  Utkarsh Bhosle &nbsp; · &nbsp; Meet Joshi &nbsp; · &nbsp; Parth Shinde &nbsp; · &nbsp; Rushikesh Kolhe
</p>

> **Initial guide review · Research proposal**<br>
> If three hospitals train a model together, does each hospital benefit? When performance falls at one site, can adapting just the final layer recover that loss?

[Problem](#problem-statement) · [Dataset and licence](#dataset-and-licence) · [Approach](#proposed-solution) · [Evaluation](#evaluation-plan) · [Technology](#technology-stack) · [Roadmap](#delivery-plan) · [References](#research-references)

## Problem statement

Hospitals prepare and scan tissue slides differently, so a model trained at one site may perform poorly at another.<br>
Pooling images requires transferring data between institutions, while training independently limits each hospital to its own examples.<br>
A shared model can improve average performance while making predictions worse at one hospital. We need to measure that loss and test whether local adaptation can reduce it.

**Prior work.** Kalra et al. studied collaboration through decentralised proxy models on CAMELYON17 [7]. We will use a central coordinator and ask a narrower question about the performance of each participating site.

**Proposed contribution.** MedHive will give each participating hospital a direct comparison between its own model, the shared model and a locally adapted version. A dashboard will flag any site where collaboration reduces performance, alongside the network traffic and privacy cost of training.

**Scope.** We will simulate hospitals on a single machine using public microscopy images. The model will classify small tissue patches. Patient diagnosis, whole-slide staging, collection of private records and live hospital deployment are outside this study.

## Dataset and licence

<img src="./assets/dataset.svg" width="100%" alt="CAMELYON17-WILDS uses 96 × 96 patches with labels based on the central 32 × 32 pixels. Sites 0, 3 and 4 train, site 1 validates and site 2 tests." />

| Item | Selection |
|---|---|
| Dataset | [CAMELYON17-WILDS v1.0](https://huggingface.co/datasets/pangwei/wilds-camelyon17), derived from the [CAMELYON17 challenge](https://camelyon17.grand-challenge.org/Data/) [1, 2] |
| Access and rights | Publicly downloadable. The [WILDS maintainers](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py) identify the dataset as [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/), a public domain dedication. This dedication applies to the data. We will track software licences separately. |
| Full labelled release | 455,954 patches from five hospitals. The compressed download is approximately 10.7 GB. |
| Input and target | Each RGB patch is 96 × 96 pixels. The positive label means the central 32 × 32 pixels contain tumour tissue. |
| Reason for selection | Hospital identifiers preserve real differences in slide preparation and imaging. A random split across clients would obscure those differences. |

<details>
<summary><strong>Hospital assignments and leakage checks</strong></summary>

| WILDS centre IDs | Role | Permitted use |
|---|---|---|
| 0, 3, 4 | Three training clients | Train separately by hospital. Reserve patient-disjoint examples at each site for local evaluation. |
| 1 | External validation | Choose settings for generalisation to a hospital outside training. |
| 2 | External test | Evaluate frozen models in Week 11. No fitting, fine-tuning or threshold selection. |

We will preserve the [official WILDS centre assignments](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/camelyon17_dataset.py). The additional within-site holdouts are a MedHive experiment. Before training we will audit patient and slide IDs, duplicate patches and class counts across partitions. We will record the split rules, seed and actual sample counts in `DATA_CARD.md`. Any reduced training subset will be identified explicitly.

</details>

## Proposed solution

<img src="./assets/architecture.svg" width="100%" alt="Three clients train locally and send updates to Flower. The server checks and averages the updates, then distributes new weights. Each site compares its local, shared and adapted models on the same holdout." />

### Training and evaluation steps

1. **Establish baselines.** Measure a majority-class predictor and logistic regression on colour histograms. Train the same small convolutional neural network (CNN) separately at each site and on pooled public training data. Pooling is restricted to the centralised benchmark.
2. **Train collaboratively.** The coordinator sends identical weights to each client. Each client trains locally and returns its update and sample count. FedAvg weights each update by its training sample count [3]. Images stay with the simulated client during this workflow.
3. **Test hospital differences.** Compare FedAvg with FedProx [4], which penalises large departures from the shared weights during local training.
4. **Personalise the model.** Freeze the shared feature extractor and fine-tune only the final classifier on each hospital's training data. Compare against unchanged FedAvg and a control with the same extra training budget [5].
5. **Measure privacy cost.** Repeat FedAvg with per-example gradient clipping and noise during local training [6]. Track cumulative privacy expenditure for each client across all rounds.
6. **Demonstrate the outcome.** Select a held-out patch, compare model scores and inspect the hospital's change in performance. Show round history, failed updates and communication volume alongside the result.

## Evaluation plan

**Primary measure** · For each participating hospital, calculate the change in area under the receiver operating characteristic curve (AUROC) on the same held-out patches.

```text
Collaboration benefit = shared AUROC − local-only AUROC
Personalisation gain  = adapted AUROC − shared AUROC
```

A negative value means the shared model scored below the hospital’s local model. We will report changes within seed-to-seed variation as inconclusive.

<img src="./assets/recovery.svg" width="100%" alt="Illustrative example only. The shared model loses 0.04 AUROC and adaptation restores 0.03, leaving a 0.01 gap to the local model." />

| Question | Evidence to report |
|---|---|
| Who benefits? | Each site's AUROC, mean across sites, worst-site score and number of sites that lose performance |
| How does the model handle unseen data? | Accuracy, AUROC, precision, recall and confusion matrix on centre 2 for models that require no local adaptation |
| What does privacy cost? | Accuracy change from ordinary FedAvg, clipping threshold, noise multiplier and cumulative ε at a stated δ per client |
| What does collaboration cost? | Uploaded and downloaded model bytes per round, total traffic, training time, peak memory and inference latency |

Use the same split and model architecture for the CNN comparisons. Run at least three matched seeds and report mean ± standard deviation. Lock configurations using validation data before the final evaluation. Publish negative results and failure cases alongside improvements.

### Results status

**No medical-image experiments have been run for this review.** The example above only demonstrates the calculation.

<details>
<summary><strong>Planned results table</strong></summary>

The table defines what the team will report. Dashes indicate pending measurements. The final column covers model exchange only.

| Training method | Mean site AUROC | Worst site AUROC | External accuracy | MB per round |
|---|---:|---:|---:|---:|
| Local CNNs | — | — | — | N/A |
| Centralised CNN | — | — | — | N/A |
| FedAvg | — | — | — | — |
| FedProx | — | — | — | — |
| FedAvg with local adaptation | — | — | N/A | — |
| FedAvg with differential privacy | — | — | — | — |

</details>

## Current challenges and limitations

| Challenge | Planned response |
|---|---|
| The largest hospital can dominate the average | Inspect each site's performance and compare sample-weighted aggregation with equal weighting. |
| Patches from one slide share visual features | Group by patient before sampling and reject any patient or slide overlap across splits. |
| A single hospital may have too few independent cases | Report patient and slide counts alongside patch counts. Mark single-class AUROC as undefined. |
| Model updates may reveal training information | Measure patch-level differential privacy. Multiple patches can belong to one patient, so this experiment cannot establish patient-level privacy. |
| Memory and training time may limit the study | Start with a small CNN and sequential clients. If necessary, use the same documented training subset across comparisons. |
| A training round may fail | Validate update shapes and finite values, record failures and retain the last valid checkpoint for recovery. |

## Technology stack

| Layer | Planned tools and responsibilities |
|---|---|
| Data | Python, WILDS, pandas, NumPy, Pillow and torchvision for metadata checks, loading and transformations |
| Model training | PyTorch for the CNN and local optimisation. Scikit-learn for simple baselines and evaluation |
| Federation | [Flower](https://flower.ai/docs/framework/tutorial-quickstart-pytorch.html) for simulation, client selection and aggregation |
| Privacy | [Opacus](https://opacus.ai/api/privacy_engine.html) for private stochastic gradient descent and privacy accounting |
| Application | FastAPI and Pydantic for prediction and metrics endpoints. Streamlit and Plotly for interactive comparisons |
| Experiment records | YAML configurations, SQLite round logs and JSON metrics keyed by run, client and seed |
| Reproducibility | Pinned Python dependencies, Make, Docker Compose, pytest, Ruff and GitHub Actions |

## Delivery plan

| Weeks | Review evidence |
|---|---|
| 1–2 | Confirm scope, baseline, primary metric and non-goals in the synopsis. |
| 3–4 | Record data rights and split counts, complete the leakage audit and reproduce the first baseline on real images. |
| 5–7 | Train local and centralised CNNs, implement FedAvg and FedProx, and publish the first validation comparison. |
| 8–9 | Test personalisation, privacy noise and aggregation weights. Document which sites lose performance and why. |
| 10–11 | Connect the dashboard, test recovery, reproduce from a fresh clone and run the locked evaluation. |
| 12 | Deliver the report, poster, demonstration video and viva. |

### Reproducibility and repository status

This initial submission contains the proposal. There is no medical training command to run yet. The Week 4 target is a single `make baseline` command that prepares the environment, retrieves the public data, checks the split and prints validation metrics. The full workflow will expose `make setup`, `make data`, `make train` and `make eval`.

We will keep images, model weights and secrets out of Git. Each experiment will record the configuration, seed, code revision, metrics and notes. The team will document third-party licences and verification steps in the project records.

**Tooling disclosure.** The team used OpenAI Codex to draft this proposal, draw the diagrams and check dataset documentation and references.

## Research references
 
[1] P. Bandi et al., [“From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge,”](https://pubmed.ncbi.nlm.nih.gov/30716025/) *IEEE Transactions on Medical Imaging*, 38(2), 550–560, 2019.

[2] P. W. Koh et al., [“WILDS: A Benchmark of in-the-Wild Distribution Shifts,”](https://proceedings.mlr.press/v139/koh21a.html) *ICML*, 2021.

[3] B. McMahan et al., [“Communication-Efficient Learning of Deep Networks from Decentralized Data,”](https://proceedings.mlr.press/v54/mcmahan17a.html) *AISTATS*, 2017.

[4] T. Li et al., [“Federated Optimization in Heterogeneous Networks,”](https://arxiv.org/abs/1812.06127) *MLSys*, 2020.

[5] L. Collins et al., [“Exploiting Shared Representations for Personalized Federated Learning,”](https://proceedings.mlr.press/v139/collins21a.html) *ICML*, 2021.

[6] M. Abadi et al., [“Deep Learning with Differential Privacy,”](https://arxiv.org/abs/1607.00133) *ACM CCS*, 2016.

[7] S. Kalra et al., [“Decentralized federated learning through proxy model sharing,”](https://www.nature.com/articles/s41467-023-38569-4) *Nature Communications*, vol. 14, 2023.
