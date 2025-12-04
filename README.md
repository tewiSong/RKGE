# RKGE: Robust Knowledge Graph Embedding

A robust knowledge graph embedding framework with certified robustness analysis, supporting multiple state-of-the-art KGE models including TransE, DistMult, ComplEx, RotatE, and pRotatE. 
Build upon [RotatE](https://openreview.net/forum?id=HkgEQnRqYQ).

## Features

- **Multiple KGE Models**: Support for TransE, DistMult, ComplEx, RotatE, and pRotatE
- **Certified Robustness**: Analyze model robustness against adversarial perturbations
- **Efficient Training**: Optimized negative sampling and adversarial training
- **Standard Benchmarks**: Evaluation on FB15k-237 and other KGE datasets

## Quick Start


### Training

```bash
# Train TransE on FB15k-237
python run.py --do_train --cuda --model TransE --data_path ./dataset/FB15k-237 --batch_size 1024 --negative_sample_size 256 --hidden_dim 200 --gamma 6.0 --lr 0.0001 --max_steps 100000 --save_checkpoint_steps 10000 --valid_steps 10000 --log_steps 100 --test_batch_size 16 -adv

# Train RotatE on FB15k-237
python run.py --do_train --cuda --model RotatE --data_path ./dataset/FB15k-237 --batch_size 1024 --negative_sample_size 256 --hidden_dim 200 --gamma 6.0 --lr 0.00005 --max_steps 100000 --save_checkpoint_steps 10000 --valid_steps 10000 --log_steps 100 --test_batch_size 16 -adv -de
```

### Evaluation

```bash
# Test trained model
python run.py --do_test --cuda --model TransE --data_path ./dataset/FB15k-237 --batch_size 1024 --hidden_dim 200 --gamma 6.0
```

### Certified Robustness Analysis

```python
from certified_robust import certified_radius_for_triple
import torch

# Load your trained model
# Calculate certified robustness radius for a triple
radius = certified_radius_for_triple(model, triple, args, sigma=0.1)
```

## Supported Models

- **TransE**: Translation-based model for knowledge graph embedding
- **DistMult**: Bilinear model for relation modeling
- **ComplEx**: Complex-valued embedding for asymmetric relations
- **RotatE**: Rotation-based model in complex space
- **pRotatE**: Self-adversarial negative sampling version of RotatE

## Key Parameters

- `--model`: Choose from {TransE, DistMult, ComplEx, RotatE, pRotatE}
- `--cuda`: Use GPU acceleration
- `--negative_sample_size`: Number of negative samples (default: 128)
- `--hidden_dim`: Embedding dimension (default: 500)
- `--gamma`: Margin for loss function (default: 12.0)
- `-adv`: Enable self-adversarial negative sampling

## Project Structure

```
RKGE/
├── run.py                 # Main training and evaluation script
├── model.py              # KGE model implementations
├── dataloader.py         # Data loading utilities
├── certified_robust.py   # Certified robustness analysis
├── example.py            # Usage examples
├── dataset/              # Benchmark datasets
└── README.md
```

