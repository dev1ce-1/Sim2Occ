# Sim2Occ

Feature transfer components for sim-to-real 3D semantic occupancy prediction.

- `protocol.py` defines alignment settings.
- `tokens.py` builds descriptors and memory banks.
- `transport.py` retrieves candidates and aligns features.
- `adapters.py` samples features and combines gradients.
- `baselines.py` provides CCSA, Deep CORAL and FDA.
- `metrics.py` computes occupancy metrics.

The full scene construction pipeline and pretrained weights will be released after paper acceptance.

## Install

```sh
python -m pip install -r requirements.txt
```

## CPU example

Run from the repository root.

```python
import torch
from sim2occ.protocol import RPA
from sim2occ.tokens import TokenRecord, select_descriptors
from sim2occ.transport import align_queries, transfer_loss

labels = torch.full((8, 8, 4), 17)
labels[3, 3, 1] = 4
visible = torch.ones_like(labels, dtype=torch.bool)
source, _ = select_descriptors(labels, visible, "sim", "source", seed=0)
query, _ = select_descriptors(labels, visible, "real", "target", seed=0)
student = torch.tensor([[1.0, 0.0]], requires_grad=True)
bank = [TokenRecord(source[0], torch.tensor([1.0, 0.0]),
                    torch.tensor([0.8, 0.6]))]
target, mass, keep, _ = align_queries(
    RPA, query, student.detach(), bank, seed=0, event=0
)
loss = transfer_loss(student, target, mass, keep, n_all=len(query))
loss.backward()
print(f"accepted={int(keep.sum())}, loss={loss.item():.4f}")
```
