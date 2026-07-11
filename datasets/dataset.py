from tokenizers import tokenizers
import torch
import tokenizers

class TextDataset:
    """
    A simple character-level text dataset for language modeling.
    Reads a raw text file, builds a character vocabulary, and returns (input, target) pairs.
    """
    def __init__(self, file_path, seq_len, vocab_size, vocab_file):
        self.seq_len = seq_len
        
        with open(file_path, 'r', encoding='utf-8') as f:
            self.data = f.read()
            
        chars = sorted(list(set(self.data)))
        self.vocab_size = vocab_size
        self.vocab_file = vocab_file

        # load vocab file if provided
        if vocab_file:
            with open(vocab_file, 'r', encoding='utf-8') as f:
                self.tokenizer = tokenizers.Tokenizer.from_file(vocab_file)
                self.vocab_size = self.tokenizer.get_vocab_size()
                file_content = ""
                for content in f:
                    file_content += content

                self.encoded_data = self.tokenizer.encode(file_content).ids
                self.encoded_data = torch.tensor(self.encoded_data, dtype=torch.long)
                
        else:
            self.stoi = {ch: i for i, ch in enumerate(chars)}
            self.itos = {i: ch for i, ch in enumerate(chars)}
            # Encode the entire dataset
            self.encoded_data = torch.tensor([self.stoi[c] for c in self.data], dtype=torch.long)
        
    def __len__(self):
        # We need to subtract seq_len because targets are shifted by 1
        return len(self.encoded_data) - self.seq_len
        
    def __getitem__(self, idx):
        # input is sequence from idx to idx+seq_len
        inputs = self.encoded_data[idx : idx + self.seq_len]
        # target is shifted by 1
        targets = self.encoded_data[idx + 1 : idx + self.seq_len + 1]
        return inputs, targets
