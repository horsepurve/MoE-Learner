# MoE-Learner

This codebase is based on [CausalPFN](https://github.com/vdblm/CausalPFN/).
```bash
# install the env for CausalPFN first:
conda env create -f env_reproduce.yaml
conda activate reproduce

# copy dataset folders from CausalPFN:
./benchmarks/IHDP/
./benchmarks/realcause_datasets/

# install *TabPFN* and other needed packages:
pip install tabpfn --no-deps --upgrade
pip install pydantic-settings
pip install einops scikit-learn tqdm safetensors
pip install "tabpfn-extensions[all] @ git+https://github.com/PriorLabs/tabpfn-extensions.git"
pip install usearch
```

NOTE: The following TabPFN version is used; newer versions are not tested.

tabpfn: 8.2.0
tabpfn-common-utils: 0.2.23
tabpfn-extensions: 0.5.0

Run:
notebook: 01_emb.ipynb
notebook: 02_knn.ipynb

Results:
| Methods | PSID CATE | PSID ATE |
| - | - | - |
| CausalPFN | 14402.010 | 0.222 | 
| This code | 13749.726 | 0.089 |

Preprint:
```bibtex
@article{ma2026data,
  title={Data-informed Adaptation of Foundation Models for Causal Effect Estimation},
  author={Ma, Chunwei and Wolfinger, Russell D},
  journal={arXiv preprint arXiv:2611.11504},
  year={2026}
}
```
