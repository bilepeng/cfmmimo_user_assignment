# Distributed Unsupervised Learning for Combinatorial User Assignment in mmWave Cell-Free Massive MIMO Using Graph Neural Networks

![GitHub](https://img.shields.io/github/license/bilepeng/cfmmimo_user_assignment)
[![DOI](https://img.shields.io/badge/doi-10.1109/TWC.2026.3701822-informational)](https://doi.org/10.1109/TWC.2026.3701822)

This repository is accompanying the paper "Distributed Unsupervised Learning
for Combinatorial User Assignment in mmWave Cell-Free Massive MIMO Using
Graph Neural Networks" (Bile Peng, Bihan Guo, Karl-Ludwig Besser, Luca Kunz,
Zhengyang Li, Ramprasad Raghunath, Anke Schmeink, Eduard A. Jorswieck,
Giuseppe Caire, and H. Vincent Poor, IEEE Transactions on Wireless
Communications, 2026, [doi:
10.1109/TWC.2026.3701822](https://doi.org/10.1109/TWC.2026.3701822)).

Parts of this work were presented at the 2024 IEEE Global Communications
Conference (Globecom) as "Distributed combinatorial optimization of downlink
user assignment in mmWave cell-free massive MIMO using graph neural
networks."


## Content

This repository contains the implementation of a customized graph neural
network (GNN) for the AP-user assignment problem in mmWave cell-free massive
MIMO (CF mMIMO) networks. The GNN is trained in an unsupervised manner using
a relaxation of the combinatorial assignment problem combined with the
augmented Lagrangian method (ALM). A teacher-student model is used to prune
the fully connected AP graph, reducing signaling overhead in the fronthaul
while preserving performance.


## Usage

Make sure that you have [Python3](https://www.python.org/downloads/) and all
necessary libraries installed on your machine, including PyTorch.

Download training and testing files from 
[https://drive.google.com/file/d/1EUDT2xYnn7E435izOrzNxPQ3g1JbgzCZ/view?usp=sharing](https://drive.google.com/file/d/1EUDT2xYnn7E435izOrzNxPQ3g1JbgzCZ/view?usp=sharing).
Put them in `data/`.

Run `python train.py` to train the model, with the following optional
arguments:

- `--device cuda`: train on a CUDA-enabled GPU. If omitted, training runs on
  the CPU.
- `--record True`: save the training and testing results (e.g., for
  visualization with Tensorboard). If omitted, results are not saved.
- `--beta <value>`: train the student model with a fixed, specified value of
  β, which determines the sparsity of the pruned graph (see Section IV-E of
  the paper). Leave this argument out to train the teacher model on the
  fully connected graph, in which case β is annealed automatically during
  training.

Examples:

```bash
# Train the teacher model (fully connected graph) on GPU and save results
python3 train.py --device cuda --record True

# Train a student model with a fixed beta on GPU and save results
python3 train.py --device cuda --record True --beta 65
```

You need Tensorboard to visualize the recorded results.


## Acknowledgements

The work of B. Peng is supported by project ML4RIS funded by German Research
Foundation (DFG) under grant 566937681. The work of E. Jorswieck and R.
Raghunath is supported partly by the Federal Ministry of Research,
Technology and Space (BMFTR), Germany, through the Project xG-RIC under
Grant 16KIS2435. The work of G. Caire was supported by the xG-RIC project,
part of the program Communication Systems "Souverän. Digital. Vernetzt."
(grant number 16KIS2429K) of the German Federal Ministry of Research,
Technology, and Space (BMFTR). The work of K.-L. Besser is supported by
Security Link. The work of A. Schmeink is supported by the Federal Ministry
of Research, Technology and Space (BMFTR) Germany partly in the project
6GEM+ under Grant 16KIS2409K and partly in the project GEM-X under Grant
16KISS004K. The work of H. V. Poor was supported in part by an Innovation
Grant from Princeton NextG.


## License and Referencing

This program is licensed under the GPLv3 license. If you in any way use this
code for research that results in publications, please cite our original
article listed above.

You can use the following BibTeX entry

```bibtex
@article{Peng2026cfmmimo,
  author = {Peng, Bile and Guo, Bihan and Besser, Karl-Ludwig and Kunz, Luca and Li, Zhengyang and Raghunath, Ramprasad and Schmeink, Anke and Jorswieck, Eduard A. and Caire, Giuseppe and Poor, H. Vincent},
  title = {Distributed Unsupervised Learning for Combinatorial User Assignment in mmWave Cell-Free Massive MIMO Using Graph Neural Networks},
  journal = {IEEE Transactions on Wireless Communications},
  year = {2026},
  publisher = {IEEE},
  doi = {10.1109/TWC.2026.3701822},
}
```
