import torch

class DistributedSampler:
    """
    Samples indices for a dataset based on DP groups.
    Ensures that different DP groups process different batches, 
    but nodes in the same DP group (e.g. different PP stages) process the exact same batches.
    """
    def __init__(self, dataset, dp_rank, dp_size, seed=42, shuffle=True):
        self.dataset = dataset
        self.dp_rank = dp_rank
        self.dp_size = dp_size
        self.seed = seed
        self.shuffle = shuffle
        
        self.num_samples = len(self.dataset) // self.dp_size
        
    def __iter__(self):
        # We use a manual seed for the generator so that ALL nodes 
        # generate the exact same global permutation of indices initially.
        g = torch.Generator()
        g.manual_seed(self.seed)
        
        if self.shuffle:
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
            
        # Drop remainder to keep lengths even across cluster
        indices = indices[:self.num_samples * self.dp_size]
        
        # Shard the global indices specifically for this DP rank.
        # e.g., if dp_size = 2, DP rank 0 gets even indices, DP rank 1 gets odd indices.
        dp_indices = indices[self.dp_rank : len(indices) : self.dp_size]
        
        assert len(dp_indices) == self.num_samples
        return iter(dp_indices)

    def __len__(self):
        return self.num_samples
