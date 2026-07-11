from models.model import Decoder
from datasets.dataset import TextDataset
from datasets.sampler import DistributedSampler
from models.config import ModelConfig
from datasets.dataloader import DataLoader
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(checkpoint, model_config, rank, world_size):
    model = Decoder(model_config).to(device)
    if rank == 0:
        model.load_state_dict(torch.load(checkpoint))
        model.eval()
    else:
        # Load the state dict from rank 0
        if rank % world_size != 0:
            model.load_state_dict(torch.load(checkpoint))
            model.eval()
    return model

def infer(model, input_text, tokenizer, max_new_tokens=50, temperature=1.0):
    model.eval()
    with torch.no_grad():
        input_ids = tokenizer.encode(input_text).to(device)
        input_ids = input_ids.unsqueeze(0)
        for _ in range(max_new_tokens):
            outputs = model(input_ids)
            next_token = torch.multinomial(outputs[:, -1, :], num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=-1)
        return tokenizer.decode(input_ids[0].tolist())
    