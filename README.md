# Revisit Multimodal Meta-Learning through the Lens of Multi-Task Learning

Official PyTorch implementation of **Kernel ModuLation (KML)** and our task-level transference analysis from the NeurIPS 2021 paper:

> **Revisit Multimodal Meta-Learning through the Lens of Multi-Task Learning**  
> [Milad Abdollahzadeh](https://scholar.google.com/citations?user=SYDsMNAAAAAJ&hl=en), [Touba Malekzadeh](https://scholar.google.com/citations?user=DgnZKiQAAAAJ&hl=en), [Ngai-Man (Man) Cheung](https://scholar.google.com/citations?user=vJQArFkAAAAJ&hl=en)  
> *Advances in Neural Information Processing Systems (NeurIPS), 2021*  
> [[Paper (NeurIPS)]](https://proceedings.neurips.cc/paper/2021/hash/7b3403f79b478699224bb449509694cf-Abstract.html) | [[arXiv]](https://arxiv.org/abs/2110.14202) | [[Project Page]](https://miladabd.github.io/KML/)

## Overview

Multimodal meta-learning extends few-shot learning to heterogeneous task distributions spanning multiple input and label domains (e.g., handwritten characters, natural objects, birds, and aircraft). Prior work such as MMAML showed that a single meta-learner trained across multiple modes can sometimes outperform separate unimodal meta-learners, attributing the gain to cross-mode knowledge transfer—yet task-level interactions during episodic training remained largely unexamined.

In this work, we study multimodal meta-learning from a **multi-task learning (MTL)** perspective:

1. **Quantifying Cross-Task Knowledge Transfer & Learning Dynamics:** Adapting the notion of *transference* from MTL to episodic meta-training, we measure the micro-level loss ratio ($LR_{i \rightarrow j}$) on an unseen meta-test task $\mathcal{T}_j$ before and after a gradient update on a meta-train source task $\mathcal{T}_i$. Tracking this metric across training reveals how constructive ($LR < 1$) and destructive ($LR > 1$) transfer evolve over time—including how tasks from simpler modes (such as Omniglot) can act as regularizers that prevent overfitting on harder domains (such as FC100) in later training stages.
<img width="958" height="672" alt="Screenshot 2026-12-11 at 10 06 12 PM" src="https://github.com/user-attachments/assets/7646784b-c0b8-4417-82f2-47816e26b29b" />

2. **Rethinking Feature-Wise Modulation (FiLM):** We show that applying channel-wise FiLM scaling and shifting in convolutional layers is mathematically equivalent to scaling an entire shared base kernel $\mathbf{W}_i$ by a single scalar ($\hat{\mathbf{W}}_i = \eta_i \mathbf{W}_i$). Because tasks from distinct modes are tightly coupled to the same base weights with limited degrees of freedom, they compete for model capacity and induce negative transfer.
<img width="951" height="441" alt="Screenshot 2026-12-11 at 10 07 31 PM" src="https://github.com/user-attachments/assets/b9ef5a4b-ac6c-49cc-b144-a4de5b26331c" />


3. **Kernel ModuLation (KML):** Inspired by hard parameter sharing in MTL, KML modulates every individual parameter of the base network's kernels as task-conditioned residual perturbations ($\hat{\mathbf{W}}_{\mathcal{T}}^l = \mathbf{W}^l \odot (\mathbf{J} + \mathbf{M}^l(\boldsymbol{\upsilon}_{\mathcal{T}}, \phi))$). Using a factorized three-branch parameter generator reduces generator parameters by ~150× compared to a single MLP while substantially improving cross-mode generalization.
<img width="960" height="503" alt="Screenshot 2026-12-11 at 10 06 49 PM" src="https://github.com/user-attachments/assets/069afe4c-3b82-432a-996a-b5a304c4c261" />


## Main Results (5-Way Few-Shot Classification)

Meta-test accuracies (%) averaged over 1,000 tasks across 2-mode, 3-mode, and 5-mode benchmarks (`2Mode†` denotes `mini-ImageNet + FC100`; `2Mode` denotes `Omniglot + mini-ImageNet`):

| Method | 2Mode† (1-shot) | 2Mode† (5-shot) | 2Mode (1-shot) | 2Mode (5-shot) | 3Mode (1-shot) | 3Mode (5-shot) | 5Mode (1-shot) | 5Mode (5-shot) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MAML | 40.53 | 54.11 | 65.18 | 74.18 | 54.40 | 66.51 | 47.19 | 58.13 |
| MMAML | 39.11 | 52.02 | 67.67 | 73.52 | 57.35 | 64.21 | 49.53 | 58.89 |
| **MMAML + KML (Ours)** | **40.73** | **53.72** | **68.01** | **77.02** | **57.68** | **67.12** | **50.31** | **60.51** |
| ProtoNet | 43.05 | 57.70 | 69.55 | 75.12 | 58.14 | 66.84 | 49.31 | 58.91 |
| MProtoNet | 43.57 | 56.03 | 70.60 | 75.72 | 59.62 | 67.51 | 51.75 | 59.95 |
| **MProtoNet + KML (Ours)** | **44.40** | **59.31** | **73.69** | **79.82** | **62.08** | **70.03** | **56.72** | **64.91** |

*(In our transference analysis from mini-ImageNet to FC100, KML increases average positive cross-mode task transfer from 27% to 41%.)*

## Getting Started

### Requirements

Install the dependencies listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Datasets

Download and preprocess the benchmark datasets (`Omniglot`, `mini-ImageNet`, `FC100`, `CUB`, and `Aircraft`) into the `data/` directory by running:

```bash
python download.py --dataset aircraft bird cifar miniimagenet
```

Alternatively, you can download the preprocessed datasets directly from the [Google Drive link](https://drive.google.com/drive/folders/1-462333899383883?usp=sharing) in the original repository and place them inside `data/`.

## Training

Use the commands below to train `MProtoNet + KML` and reproduce the multimodal few-shot classification benchmarks:

### 2-Mode (`Omniglot` & `mini-ImageNet`)

| Setup | Command |
| :--- | :--- |
| **5-way 1-shot** | `python main.py --multimodal_few_shot omniglot miniimagenet --kml-model True --output-folder kml_2mode_5w1s` |
| **5-way 5-shot** | `python main.py --multimodal_few_shot omniglot miniimagenet --kml-model True --num-samples-per-class 5 --output-folder kml_2mode_5w5s` |

### 2-Mode† (`mini-ImageNet` & `FC100`)

| Setup | Command |
| :--- | :--- |
| **5-way 1-shot** | `python main.py --multimodal_few_shot miniimagenet FC100 --kml-model True --output-folder kml_2mode_dag_5w1s` |
| **5-way 5-shot** | `python main.py --multimodal_few_shot miniimagenet FC100 --kml-model True --num-samples-per-class 5 --output-folder kml_2mode_dag_5w5s` |

### 3-Mode (`Omniglot`, `mini-ImageNet` & `FC100`)

| Setup | Command |
| :--- | :--- |
| **5-way 1-shot** | `python main.py --multimodal_few_shot omniglot miniimagenet FC100 --kml-model True --output-folder kml_3mode_5w1s` |
| **5-way 5-shot** | `python main.py --multimodal_few_shot omniglot miniimagenet FC100 --kml-model True --num-samples-per-class 5 --output-folder kml_3mode_5w5s` |

### 5-Mode (`Omniglot`, `mini-ImageNet`, `FC100`, `CUB` & `Aircraft`)

| Setup | Command |
| :--- | :--- |
| **5-way 1-shot** | `python main.py --multimodal_few_shot omniglot miniimagenet FC100 bird aircraft --kml-model True --output-folder kml_5mode_5w1s` |
| **5-way 5-shot** | `python main.py --multimodal_few_shot omniglot miniimagenet FC100 bird aircraft --kml-model True --num-samples-per-class 5 --output-folder kml_5mode_5w5s` |

## Evaluation

To evaluate a saved checkpoint on meta-test tasks, pass the `--eval` flag along with `--checkpoint`. For example, to evaluate the 3-mode 5-way 1-shot model:

```bash
python main.py --multimodal_few_shot omniglot miniimagenet FC100 --kml-model True --checkpoint ./train_dir/kml_3mode_5w1s/model_gatedconv_30000.pt --eval
```

## Citation

If you find this code or our transference analysis useful in your research, please cite:

```bibtex
@inproceedings{abdollahzadeh2021revisit,
  title={Revisit Multimodal Meta-Learning through the Lens of Multi-Task Learning},
  author={Abdollahzadeh, Milad and Malekzadeh, Touba and Cheung, Ngai-Man Man},
  booktitle={Advances in Neural Information Processing Systems},
  volume={34},
  pages={14632--14644},
  year={2021}
}
```

## Authors & Acknowledgements

* **Authors:** Milad Abdollahzadeh, Touba Malekzadeh, Ngai-Man (Man) Cheung (Singapore University of Technology and Design)
* **Acknowledgements:** Supported by SUTD project PIE-SGP-AI-2018-01 and the National Research Foundation Singapore under its AI Singapore Programme (Award Number: AISG-100E2018-005). Codebase builds upon [MMAML](https://github.com/shaohua0116/MMAML-tensorflow) and [ProtoNet](https://github.com/jakesnell/prototypical-networks).
