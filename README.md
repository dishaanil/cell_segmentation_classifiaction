# Cell Segmentation and Nucleus Classification in Microscopy Images

## Overview

This project focuses on **instance segmentation and classification of cell nuclei** in microscopy images. The goal is to identify and separate individual nuclei and classify each one into one of four biologically relevant cell types:

- **Epithelial**
- **Lymphocyte**
- **Neutrophil**
- **Macrophage**

This work was developed as part of a medical image analysis / computer vision pipeline, where the challenge was not only to detect nuclei accurately, but also to correctly assign a class label to each segmented instance.

The project explores multiple deep learning approaches and compares them in terms of:
- segmentation quality
- classification performance
- robustness on small datasets
- training efficiency
- interpretability of the modeling pipeline

Because the dataset was relatively small and class distribution was imbalanced, this project involved multiple rounds of experimentation and refinement before arriving at the final approach.

---

## Problem Statement

Microscopy images often contain **densely packed, overlapping, and morphologically similar nuclei**, which makes instance-level segmentation challenging. In addition, different nucleus types can appear visually similar while still being biologically distinct.

The main task in this project was therefore to build a system that could:

1. **Detect each nucleus**
2. **Segment each nucleus instance**
3. **Assign the correct cell-type label**
4. **Generate predictions in the expected competition / evaluation format**

This is a structured prediction problem that combines both:
- **instance segmentation**
- **multi-class classification**

---

## Dataset and Annotation Format

The training data consisted of microscopy image slides paired with **XML-based polygon annotations**. Each annotated nucleus included:
- a polygon region
- a class label corresponding to the cell type

The XML annotations were parsed to generate:
- **instance masks**
- **bounding boxes**
- **class labels**

A separate validation split was used for local model comparison and scoring.

### Classes

The project predicts the following four nucleus categories:

| Class | Description |
|------|-------------|
| Epithelial | Tissue / epithelial cell nuclei |
| Lymphocyte | Immune-related lymphocyte nuclei |
| Neutrophil | Immune-related neutrophil nuclei |
| Macrophage | Immune-related macrophage nuclei |

---

## Methodology

This project followed an **iterative experimentation strategy** rather than committing to a single model from the start. Multiple architectures were implemented and compared in order to understand the trade-offs between segmentation quality, classification quality, computational cost, and training stability.

### 1. Initial Approach: Mask R-CNN

The first end-to-end model explored was **Mask R-CNN with a ResNet-50-FPN backbone**, initialized with pretrained weights.

#### Why this was chosen
Mask R-CNN is a natural fit for this task because it can jointly perform:
- object detection
- instance segmentation
- classification

This made it an attractive starting point for solving the full problem in a single model.

#### What was implemented
The standard Mask R-CNN architecture was adapted by replacing:
- the **box classifier head**
- the **mask prediction head**

so that the model could predict the four nucleus classes (plus background).

Training was performed on randomly sampled **512 × 512 image patches** extracted from the original microscopy slides.

#### Observations
Although this architecture provided a complete detection + segmentation pipeline, the initial training runs showed several limitations:
- unstable region proposals
- noisy or poorly localized masks
- lower early validation performance
- long training times on Colab GPU

The first version of Mask R-CNN achieved an approximate local **mean F1-score of 0.30**, which suggested that the model was struggling to generalize with the available data and training setup.

---

### 2. Modular Segmentation Pipeline: U-Net + Watershed + ResNet-18

To simplify the problem and better understand where the model was failing, the next set of experiments used a more modular pipeline.

This pipeline separated the task into two stages:
1. **nucleus segmentation**
2. **cell-type classification**

#### Segmentation with U-Net
A custom **U-Net** was implemented for binary nucleus segmentation.

The loss function combined:
- **Binary Cross-Entropy (BCE) loss**
- **Dice loss**

This was chosen to improve:
- class imbalance handling
- mask boundary quality
- overlap sensitivity

#### Why BCE + Dice
Microscopy segmentation often suffers from:
- strong foreground / background imbalance
- small object boundaries that are easy to miss

Dice loss helps encourage overlap between predicted and true masks, while BCE stabilizes pixel-level training.

#### Instance separation with watershed
Because U-Net outputs a **binary foreground mask**, it does not directly separate touching nuclei into different instances.

To address this, **watershed-based post-processing** was applied to split connected nuclei into individual instances.

#### Classification with ResNet-18
After separating nucleus instances, each cropped nucleus was passed into a lightweight **ResNet-18 classifier** for cell-type prediction.

This made the pipeline easier to debug because segmentation and classification could be improved independently.

#### Observations
This modular setup produced:
- cleaner nuclear boundaries
- fewer severe segmentation failures
- better interpretability of model behavior

However, it still depended heavily on post-processing quality. If watershed over-split or merged nuclei incorrectly, classification quality suffered downstream.

This approach achieved a local **mean F1-score of approximately 0.51**, representing a meaningful improvement over the first Mask R-CNN attempt.

---

### 3. Encoder-Based Segmentation Experiments (SMP)

To improve feature extraction, additional experiments were run using **Segmentation Models PyTorch (SMP)**.

Pretrained encoders tested included:
- **ResNet34**
- **EfficientNet-B0**

#### Motivation
These backbones were chosen to explore whether stronger pretrained visual features would improve segmentation performance, especially given the limited amount of labeled microscopy data.

#### Observations
These models generally converged faster and showed improved feature learning in early training, but the gains were limited by:
- the small dataset size
- class imbalance
- overfitting after relatively few epochs

Performance in this stage remained in the approximate **0.48–0.49** F1 range, which was close to but not clearly better than the modular U-Net pipeline.

---

### 4. Final Approach: Revisited Mask R-CNN

After learning from the earlier experiments, the final model returned to **Mask R-CNN**, but with a more refined training and inference pipeline.

#### Improvements made
Compared to the initial version, this later Mask R-CNN setup benefited from:
- better understanding of the annotation format
- cleaner patch-based training
- improved handling of invalid or degenerate bounding boxes
- stronger tuning of the detection + segmentation workflow
- more reliable full-slide inference through tiled prediction

#### Inference strategy
Since microscopy slides are larger than the training crop size, full-slide inference was performed using:
- **tiled prediction**
- overlapping windows
- thresholded mask filtering
- per-class instance map construction

This allowed the model to generate slide-level predictions without requiring the full image to fit into GPU memory.

#### Final result
The refined Mask R-CNN model achieved a local **mean F1-score of approximately 0.60**, making it the strongest-performing approach among the models tested in this project.

---

## Design Choices

Several modeling and implementation decisions were made deliberately based on dataset size, annotation quality, and competition-style evaluation constraints.

### Segmentation Backbone
- Started with **U-Net** for fast experimentation and easier debugging
- Returned to **Mask R-CNN (ResNet-50-FPN)** for full end-to-end instance segmentation

### Loss Function
For semantic / binary segmentation experiments, a combined:
- **Binary Cross-Entropy (BCE)**
- **Dice Loss**

was used to better handle class imbalance and improve mask overlap.

### Instance Separation
For U-Net-based outputs, **watershed post-processing** was used to split connected nuclei into individual instances.

### Classification
A separate **ResNet-18 classifier** was used in the modular pipeline to label segmented nuclei after instance separation.

### Validation Strategy
The competition’s official evaluation metric was **Weighted Panoptic Quality (wPQ)**, which jointly rewards:
- correct segmentation
- correct classification
- performance on rarer cell types

For local experimentation, a simpler **mean F1-score** was used on the shared validation set because it allowed faster and more interpretable model comparisons during development.

### Tiled Inference
Since full microscopy slides are large, inference was done with:
- **512 × 512 tiles**
- overlapping stride
- full-slide reconstruction from patch predictions

This enabled efficient inference while preserving model performance on high-resolution imagery.

---

## Challenges

This project involved several real-world challenges that significantly influenced both model design and training behavior.

### 1. Limited Training Data
The dataset contained only around **300 labeled training images**, which is relatively small for deep learning-based instance segmentation.

This created several issues:
- rapid overfitting
- unstable validation performance
- limited generalization to new slides

Because of this, transfer learning and patch-based training became important parts of the pipeline.

---

### 2. Class Imbalance
The class distribution was not uniform.

Some nucleus types, especially:
- **Lymphocyte**
- **Epithelial**

appeared much more frequently than:

- **Macrophage**
- **Neutrophil**

This made it harder for the model to learn minority classes effectively and likely contributed to weaker rare-class performance.

---

### 3. Computational Cost
The strongest end-to-end architecture, **Mask R-CNN**, was also the most computationally expensive.

Typical challenges included:
- long epoch times
- expensive full-slide inference
- slower experimentation cycles
- Colab GPU constraints

A single 15-epoch Mask R-CNN training run could take **3+ hours**, which limited how quickly different hyperparameter ideas could be tested.

---

### 4. Annotation Quality and XML Edge Cases
The XML annotation files occasionally contained problematic regions, including:
- invalid polygons
- degenerate shapes
- zero-area bounding boxes

These issues required careful filtering during preprocessing to avoid:
- training instability
- runtime errors
- invalid targets during detection training

This turned annotation parsing into a non-trivial part of the pipeline.

---

### 5. Instance Separation Errors
For the modular U-Net pipeline, watershed post-processing introduced its own failure modes.

Common issues included:
- **merging** neighboring nuclei into one instance
- **over-splitting** a single nucleus into multiple predicted instances

Because classification happened after segmentation, these errors could propagate directly into the final predictions.

---

### 6. Evaluation Approximation
The competition’s official metric, **Weighted Panoptic Quality (wPQ)**, is more nuanced than a simple segmentation score.

During development, a local **mean F1-score approximation** was used to compare models quickly. While useful for ranking models during iteration, it was not a perfect substitute for the final competition metric.

This meant that:
- local improvements did not always perfectly translate to leaderboard improvements
- evaluation had to balance practicality with fidelity

---

## Key Learnings

This project reinforced several important lessons in deep learning for medical / microscopy imaging:

- **End-to-end models are powerful, but not always the easiest starting point**
- **Small datasets require careful architecture selection and regularization**
- **Annotation quality can be just as important as model design**
- **Modular pipelines can be easier to debug than monolithic ones**
- **Instance segmentation quality often depends heavily on post-processing and evaluation design**
- **Inference strategy matters as much as training when working with high-resolution biomedical images**

---

## Final Outcome

The final system is a **Mask R-CNN-based nucleus instance segmentation pipeline** with:
- XML-to-mask preprocessing
- patch-based training
- tiled full-slide inference
- per-class instance map generation
- run-length encoded output formatting for submission

Across the explored approaches, the final refined Mask R-CNN configuration gave the strongest local performance and served as the final submission pipeline for the project.

