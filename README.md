# Reseaarch-Paper-Implementations


## Project Structure

```
alexnet/
├── main.py        # Entry point — orchestrates training and evaluation
├── model.py       # AlexNet architecture definition
├── dataset.py     # Dataset class and DataLoader factory
├── trainer.py     # Training and evaluation logic
├── config.py      # Hyperparameters and global settings
└── README.md
```

---

## Requirements

- Python 3.8+
- PyTorch 1.10+
- torchvision
- Pillow

Install dependencies:

```bash
pip install torch torchvision pillow
```

---

## Quickstart

```bash
python main.py
```

MNIST data will be downloaded automatically to `./data/` on first run.

---

## Configuration

All hyperparameters live in `config.py` — no need to touch other files:

| Parameter | Default | Description |
|---|---|---|
| `BATCH_SIZE` | 64 | Samples per training batch |
| `EPOCHS` | 5 | Number of training epochs |
| `LEARNING_RATE` | 0.001 | Adam optimizer learning rate |
| `NUM_CLASSES` | 10 | Output classes (digits 0–9) |
| `DROPOUT` | 0.5 | Dropout probability in classifier |
| `DATA_ROOT` | `./data` | Directory to store downloaded data |

---
