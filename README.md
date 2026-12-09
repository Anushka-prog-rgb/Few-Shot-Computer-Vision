# Improving Few-Shot Learning on CIFAR-10
### Entropy-Based Sample Selection with Prototypical Networks

**Author:** Anushka Mani Tripathi — BS in Data Science & AI, IIT Madras Zanzibar
**Guides:** Prof. Tushar Shinde and Prof. Hitika Tiwari
**Course:** Computer Vision (End-Semester Project), Oct 2025 – Jan 2026

---

## Overview

Deep learning models usually need large labelled datasets. **Few-shot learning** tries to classify images using only a handful of labelled examples per class (1–15 "shots").

This project builds on **Prototypical Networks (ProtoNets)**. Standard ProtoNets treat every sample equally, so they can be thrown off by easy or ambiguous examples. This project adds **entropy-based picking**. It measures how uncertain the model is about each query image and focuses on the most uncertain (most informative) ones.

## Method

### 1. Feature extractor
The backbone is a **ResNet-18 pretrained on ImageNet**, with its classification head removed (`fc = Identity`). It turns each image into a 512-dimensional embedding $f_\theta(x)$. Images are resized to 224×224 and normalised.

### 2. Prototypical Network
For each class $k$ in an episode, the **prototype** is the mean embedding of its support images:

$$p_k = \frac{1}{|S_k|} \sum_{(x_i, y_i) \in S_k} f_\theta(x_i)$$

A query image is assigned to the nearest prototype. The logits are the negative Euclidean distances:

$$p(y = k \mid x) \propto \exp\big(-\lVert f_\theta(x) - p_k \rVert\big)$$

### 3. Entropy-based picking (core idea)
For every query, the code computes the entropy of its predicted class distribution:

$$H(x) = -\sum_c p(c \mid x) \log p(c \mid x)$$

Each episode keeps the **highest-entropy queries** (the top `q_query // 2`), i.e. the samples the model is least sure about. These hard samples carry the most information about where the class boundaries lie.

### Episode setup
| Setting | Value |
|---|---|
| Dataset | CIFAR-10 (test split) |
| N-way | 5 classes per episode |
| K-shot | 1 to 15 |
| Queries per class | 15 sampled, top-entropy subset kept |
| Episodes per shot setting | 20 |
| Classifier | Nearest prototype (Euclidean) |

## Results

Few-shot accuracy on CIFAR-10 (5-way) with entropy-based picking:

| Shots | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Accuracy (%)** | 78.24 | 80.46 | 80.86 | 84.98 | 85.40 | 84.26 | 85.20 | 85.70 | 86.62 | **88.90** | 86.30 | 86.78 | 86.30 | 88.76 | 87.42 |

**Key observations**
- Accuracy climbs quickly from **1 to 5 shots** (78.2% → 85.4%).
- It levels off after about **10 shots** (peak 88.9%), so adding more examples gives diminishing returns.
- In the presentation's comparison, entropy picking scores above both the baseline ProtoNet and the graph-regularised ProtoNet at every shot count.

<!-- Add your plot: save it as images/accuracy_vs_shots.png and remove these comment markers -->
<!-- ![Accuracy vs shots](images/accuracy_vs_shots.png) -->

## Repository structure

```
├── cv_final_endsem.py                 # Main script: data, model, entropy sampler, evaluation, plot
├── Computer_Vision_Presentation.pdf   # Project slides
├── images/                            # (optional) result plots
└── README.md
```

## How to run

**1. Install dependencies**
```bash
pip install torch torchvision numpy matplotlib tqdm
```

**2. Run the script**
```bash
python cv_final_endsem.py
```
The first run downloads CIFAR-10 (~170 MB) into `./data`. The script evaluates 1- to 10-shot accuracy, prints the results and plots the accuracy curve.

> Runs on CPU by default. For a GPU, change `device = torch.device("cpu")` to `torch.device("cuda" if torch.cuda.is_available() else "cpu")` and move tensors to `device`.

You can also open it in **Google Colab** (the original notebook was built there).

## Limitations

- Computing entropy for every query adds a small amount of extra work per episode.
- Results depend heavily on the quality of the pretrained backbone's embeddings.
- Gains get smaller beyond about 10 shots.
- CIFAR-10 has only 10 classes, and the backbone was pretrained on ImageNet, so this is not a strict "unseen-class" benchmark.

## Future work

- Combine entropy picking with **active learning**.
- Test on larger few-shot benchmarks: **miniImageNet**, **tieredImageNet**.
- Add **graph regularisation** of prototypes, with an adaptive *k* for the neighbourhood graph.
- Use entropy picking during **episodic fine-tuning** of the backbone, not only at evaluation time.

## References

- Snell, J., Swersky, K., & Zemel, R. (2017). *Prototypical Networks for Few-shot Learning.* NeurIPS.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images* (CIFAR-10).
