# FusePert

**FusePert predicts transcriptional responses by integrating gene descriptions, prior knowledge graphs and expression profiles.**

## Overview

Given a control expression profile and one or two target genes, FusePert predicts the expression of each measured gene after perturbation. The model combines language-model embeddings of gene descriptions with biological prior graphs. It learns from expression profiles by representing each gene in two roles, as a perturbation target and as a measured readout. This allows a gene’s responses to other perturbations to inform predictions for that gene even when it was never targeted during training.

![FusePert architecture, prediction tasks and network analyses](FusePert_Overview.png)

## Getting started

The [FusePert tutorials](https://fusepert.readthedocs.io/en/latest/) include worked examples with saved outputs. Start with the [data setup guide](https://fusepert.readthedocs.io/en/latest/installation.html) and the [K562 walkthrough](https://fusepert.readthedocs.io/en/latest/tutorials/single_perturbation/K562/01_preprocess.html).

| Task | Tutorial |
| --- | --- |
| Predict responses to held-out targets | [Single-gene prediction](https://fusepert.readthedocs.io/en/latest/single.html) |
| Evaluate predictions in a new cellular context | [Cross-context prediction](https://fusepert.readthedocs.io/en/latest/cross-context.html) |
| Predict responses to gene pairs | [Combinatorial prediction](https://fusepert.readthedocs.io/en/latest/paired.html) |
| Explore relationships between targets and downstream genes | [K562 network analysis](https://fusepert.readthedocs.io/en/latest/networks.html) |

## Installation

Use Python 3.11 or later in a dedicated environment. For GPU training, install a PyTorch build compatible with your CUDA environment first. Choose one of the methods below.

### Install from the wheel (recommended)

Open [fusepert-1.2.0-py3-none-any.whl](./fusepert-1.2.0-py3-none-any.whl) and select **Download raw file**. In the directory containing the downloaded wheel, run

```bash
python -m pip install ./fusepert-1.2.0-py3-none-any.whl
```

To include JupyterLab and the network analysis tools, use this command instead.

```bash
python -m pip install "./fusepert-1.2.0-py3-none-any.whl[notebooks,networks]"
```

### Install from source

```bash
git clone https://github.com/RucDongLab/FusePert.git
cd FusePert
python -m pip install .
```

For the notebook and network analysis dependencies, replace the last command with `python -m pip install ".[notebooks,networks]"`.

The package includes the GEARS gene vocabulary. See the [data setup guide](https://fusepert.readthedocs.io/en/latest/installation.html) for datasets and biological priors and [Data and downloads](https://fusepert.readthedocs.io/en/latest/downloads.html) for split files and example notebooks.

### Check the installation

```python
import fusepert as fp
from fusepert import combinatorial

print(fp.__version__)  # 1.2.0
single = fp.TrainingConfig(run_name="single_gene")
paired = combinatorial.TrainingConfig(run_name="gene_pairs")
print(single.train_batch_size, paired.train_batch_size)  # 512 128
```

## Python API

Use `fp.pp` for preprocessing, `fp.priors` for prior construction, `fp.tl` for training and `fp.evaluation` for scoring predictions. The `fusepert.combinatorial` namespace provides the corresponding workflows for gene pairs.

After training, `fp.networks.export_func_resp` exports the functional similarity and response networks from a checkpoint. See the [network tutorial](https://fusepert.readthedocs.io/en/latest/networks.html) for the inputs and an example analysis.

## Citation

Kangning Dong and Shihua Zhang. *FusePert predicts transcriptional responses by integrating gene descriptions, prior knowledge graphs and expression profiles*. Manuscript in preparation.
