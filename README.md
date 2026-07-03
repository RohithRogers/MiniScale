# Distributed Training Engine

A from-scratch distributed deep learning training engine implementing **Data Parallelism (DP)**, **Pipeline Parallelism (PP)** with micro-batching, and a fully custom TCP socket-based communication backend.

---

## Architecture Overview

```
                    DP Group 0              DP Group 1
                 (dp_rank = 0)           (dp_rank = 1)
               ┌──────────────┐        ┌──────────────┐
PP Stage 0     │    Rank 0    │        │    Rank 2    │   ← Embeddings + first N layers
               └──────┬───────┘        └──────┬───────┘
                      │  activations           │  activations
               ┌──────▼───────┐        ┌──────▼───────┐
PP Stage 1     │    Rank 1    │        │    Rank 3    │   ← Last N layers + LN + Head + Loss
               └──────────────┘        └──────────────┘
                      │                        │
                      └──── DP Grad Sync ───────┘
```

---

## Modules

### `communication/`

#### `Message`
Serializes and deserializes arbitrary Python and PyTorch objects over TCP.

```python
from communication.message import Message

msg = Message(payload)          # auto-infers type
msg = Message(payload, message_type=Message.TYPE_CHECKPOINT)

raw_bytes = msg.to_bytes()
msg = Message.from_bytes(raw_bytes)
```

**Message Types**

| Constant | Value | Payload |
|---|---|---|
| `TYPE_TENSOR` | 1 | `torch.Tensor` |
| `TYPE_TENSORS` | 2 | `list[Tensor]` |
| `TYPE_TEXT` | 3 | `str` |
| `TYPE_GRADIENT` | 4 | gradient tensor (manual) |
| `TYPE_CHECKPOINT` | 5 | `dict[str, Tensor]` (state dict) |
| `TYPE_CONTROL` | 6 | control signal |
| `TYPE_OBJECT` | 7 | any Python object |

---

#### `SocketBackend`
Low-level TCP socket wrapper for sending and receiving `Message` objects.

```python
from communication.socket_backend import SocketBackend

backend = SocketBackend(host='localhost', port=12345)
backend.listen(backlog=5)                # server: start listening

conn = backend.accept_connection()       # server: accept a client
conn = backend.connect(port=12346)       # client: connect to a server

backend.send_data(conn, payload)         # send any object
data = backend.receive_data(conn)        # receive and deserialize

backend.close_connection(conn)
backend.close()
```

---

#### `Communicator`
High-level distributed collective API. Establishes a fully connected mesh automatically on construction.

```python
from communication.communicator import Communicator

comm = Communicator(rank=0, world_size=4)
# Blocks until all peers have connected

comm.send(data, dst=1)          # send any object to rank 1
data = comm.recv(src=1)         # receive from rank 1 (returns object)
data = comm.recv(src=1, out=t)  # in-place copy to tensor t

comm.broadcast(data, src=0)     # broadcast from rank 0 to all
comm.all_reduce(tensor, op='sum')  # synchronous all-reduce
```

---

### `models/`

#### `ModelConfig`
Dataclass holding all model hyperparameters.

```python
from models.config import ModelConfig, Positional_Encoding, Activation_Function

config = ModelConfig(
    vocab_size=50257,
    hidden_size=768,
    num_heads=12,
    num_layers=12,
    intermediate_size=3072,
    max_position_embeddings=1024,
    position_encoding=Positional_Encoding.LEARNED,  # LEARNED | SINUSOIDAL | ROPE
    activation=Activation_Function.GELU,             # GELU | RELU | SWISH | SILU
    dropout=0.1,
)
```

#### `Decoder`
Decoder-only (GPT-style) transformer. Supports full or partial pipeline instantiation.

```python
from models.model import Decoder

# Full model (for pure Data Parallelism)
model = Decoder(config)

# Partial model for Pipeline Parallelism
# pp_stage: which stage this node is (0-indexed)
# pp_size:  total number of pipeline stages
model = Decoder(config, pp_stage=0, pp_size=4)   # Stage 0: embeddings + layers[0:3]
model = Decoder(config, pp_stage=3, pp_size=4)   # Stage 3: layers[9:12] + head

out = model(inputs)    # accepts token indices (stage 0) or activation tensors (other stages)
```

Layer distribution is computed automatically: layers are divided as evenly as possible, with remainder layers distributed to earlier stages.

---

### `datasets/`

#### `TextDataset`
Character-level text dataset for language modeling.

```python
from datasets.dataset import TextDataset

dataset = TextDataset(file_path='data.txt', seq_len=128)
dataset.vocab_size   # int: number of unique characters
dataset.stoi         # dict[str, int]: char → index
dataset.itos         # dict[int, str]: index → char

inputs, targets = dataset[idx]   # targets = inputs shifted by 1
len(dataset)                     # number of sequences
```

#### `DistributedSampler`
Shards dataset indices across the **Data Parallel** dimension. Ensures all pipeline stages within the same DP replica see identical data.

```python
from datasets.sampler import DistributedSampler

sampler = DistributedSampler(
    dataset,
    dp_rank=0,    # this node's DP rank (0..dp_size-1)
    dp_size=2,    # number of DP replicas
    seed=42,      # shared shuffle seed
    shuffle=True,
)
```

#### `DataLoader`
Simple batch iterator over a dataset and sampler.

```python
from datasets.dataloader import DataLoader

loader = DataLoader(dataset, sampler, batch_size=32)

for inputs, targets in loader:
    ...   # inputs: (B, T), targets: (B, T)
```

---

### `trainer/`

#### `Trainer`
Orchestrates the full training loop with Data Parallelism and Pipeline Parallelism (with optional GPipe-style micro-batching).

```python
from trainer.trainer import Trainer

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    train_loader=train_loader,
    communicator=comm,

    # Pipeline Parallelism config
    pp_rank=0,            # this node's stage index (0-indexed)
    pp_size=2,            # total number of pipeline stages
    pp_next_rank=1,       # communicator rank of the next stage (None if last)
    pp_prev_rank=None,    # communicator rank of the prev stage (None if first)

    # Data Parallelism config
    dp_group=[0, 2],      # list of comm ranks that are DP replicas of this stage

    # Micro-batching
    num_microbatches=4,   # 1 = naive pipeline, >1 = GPipe-style micro-batching

    device='cpu',         # or 'cuda'
)

trainer.train(epochs=10)
```

**How micro-batching works:**
With `num_microbatches=M`, each batch is split into M equal chunks along the batch dimension. The trainer executes a **full forward sweep** across all M micro-batches first, buffering activations, and then executes a **full backward sweep in reverse order**. Gradients accumulate naturally across micro-batches before a single `optimizer.step()` is called. This dramatically reduces pipeline bubbles compared to the naive approach.

---

## Quick-Start Example

```python
import torch
import multiprocessing as mp
from communication.communicator import Communicator
from models.config import ModelConfig
from models.model import Decoder
from datasets.dataset import TextDataset
from datasets.sampler import DistributedSampler
from datasets.dataloader import DataLoader
from trainer.trainer import Trainer

def worker(rank, world_size):
    comm = Communicator(rank, world_size)

    dataset = TextDataset("data.txt", seq_len=128)
    config = ModelConfig(vocab_size=dataset.vocab_size, hidden_size=256,
                         num_heads=4, num_layers=8, intermediate_size=512)

    model = Decoder(config, pp_stage=rank, pp_size=world_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4)
    sampler = DistributedSampler(dataset, dp_rank=0, dp_size=1)
    loader = DataLoader(dataset, sampler, batch_size=16)

    trainer = Trainer(
        model=model, optimizer=optimizer, train_loader=loader,
        communicator=comm, pp_rank=rank, pp_size=world_size,
        pp_next_rank=rank + 1 if rank < world_size - 1 else None,
        pp_prev_rank=rank - 1 if rank > 0 else None,
        dp_group=[rank], num_microbatches=4, device='cpu'
    )
    trainer.train(epochs=5)
    comm.backend.close()

if __name__ == "__main__":
    world_size = 2
    mp.spawn(worker, args=(world_size,), nprocs=world_size)
```

---

## Project Structure

```
Distributed_training/
├── communication/
│   ├── message.py          # Message serialization (supports all Python/PyTorch types)
│   ├── socket_backend.py   # Low-level TCP socket operations
│   └── communicator.py     # High-level collective API (mesh, all_reduce, broadcast)
├── models/
│   ├── config.py           # ModelConfig dataclass
│   ├── model.py            # Decoder model (full or pipeline-stage-partitioned)
│   ├── attention.py        # Multi-head self-attention
│   ├── mlp.py              # Feed-forward block
│   └── transformer.py      # TransformerBlock (attention + MLP + norms)
├── datasets/
│   ├── dataset.py          # TextDataset (char-level)
│   ├── sampler.py          # DistributedSampler (DP-aware sharding)
│   └── dataloader.py       # DataLoader (batching)
├── trainer/
│   └── trainer.py          # Trainer (DP + PP + GPipe micro-batching)
├── shakespeare.txt         # Sample dataset
├── test.py                 # Communication module tests
└── test_trainer.py         # End-to-end DP+PP+micro-batch training test
```
