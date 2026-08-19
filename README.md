# AbL2BO: Large Language Model Surrogates for Bayesian Optimization of Antibody Sequences
<div align="center">

[![Python](https://img.shields.io/badge/Python-3.12.5-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6.0-red.svg)](https://pytorch.org/)
[![BoTorch](https://img.shields.io/badge/BoTorch-0.11.3-pink.svg)](https://botorch.org/)
![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Transformers-yellow.svg)
[![CUDA](https://img.shields.io/badge/CUDA-11.8+-green.svg)](https://developer.nvidia.com/cuda-toolkit)

</div>

---

## AbL2BO
AbL2BO aims to suggest iteratively high-affinity antibody sequences for a given target antigen. In the Ab-L3BO model, the antibody-specific pre-trained large language model, Ab-RoBERTa, integrated with LoRA and LA is utilized as a surrogate function. Ab-RoBERTa is descrived in detail in [this paper](), and originally released at this location. 

AbL2BO leverages a warm-start initialization using Ab-RoBERTa, which was pre-trained on a large-scale antibody sequence dataset. This enables AbL2BO to outperform Gaussian Processes trained from random initialization. Ab-RoBERTa is publicly available at [HuggingFace](https://huggingface.co/mogam-ai/Ab-RoBERTa).

To reference this work in your research, use the following citation:
```
@..
title={Large Language Model Surrogates for Bayesian Optimization of Antibody Sequences}
```

#
<img src="image/Figure1.png" width="100%" />

---

## Use
The model is capable of iteratively generating candidate antibody sequences with high binding affinity for a specified target antigen.

## Prerequisite
### Data
- **Pool of candidate sequences designed to target the specified antigen**
    - (example) `data/Sequence_pool.csv`
    -  This data was obtained from https://github.com/mit-ll/AlphaSeq_Antibody_Dataset.git
    -  (citation) Engelhart E, Emerson R, Shing L, Lennartz C, Guion D, Kelley M, Lin C, Lopez R, Younger D, Walsh ME. A dataset comprised of binding interactions for 104,972 antibodies against a SARS-CoV-2 peptide. Sci Data. 2022 Oct 26;9(1):653. doi: 10.1038/s41597-022-01779-4. PMID: 36289234.
- **initial set of sequence data**
    - (example) `data/Sequence_init.csv`

### Code Environment
- This study was conducted using a single NVIDIA A100-SXM4 GPU with 40GB of memory
- create conda environment:
```bash 
git clone https://github.com/mogam-ai/AbL2BO.git
conda env create -f environment.yaml 
conda activate AbL2BO
```
## Demo example

- Configure your setup using the config file. A default configuration is available at `config/config.yaml`
- Run AbL2BO: 
```bash
CUDA_VISIBLE_DEVICES=0 python AbL2BO.py
```

## Contributors
**Eunna Huh, Seungjin Choi, Hyunjin Shin** \
<img src="image/logo.png" width="35%"/>