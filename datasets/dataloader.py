import torch

class DataLoader:
    """
    A simple dataloader that batches data from a dataset according to a sampler.
    """
    def __init__(self, dataset, sampler, batch_size):
        self.dataset = dataset
        self.sampler = sampler
        self.batch_size = batch_size
        
    def __iter__(self):
        batch_inputs = []
        batch_targets = []
        
        for idx in self.sampler:
            inputs, targets = self.dataset[idx]
            batch_inputs.append(inputs)
            batch_targets.append(targets)
            
            if len(batch_inputs) == self.batch_size:
                yield torch.stack(batch_inputs), torch.stack(batch_targets)
                batch_inputs = []
                batch_targets = []
                
        # We drop the last incomplete batch to keep distributed batch sizes consistent
        
    def __len__(self):
        return len(self.sampler) // self.batch_size
