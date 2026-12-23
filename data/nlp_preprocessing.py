import torch
import torch.nn as nn
from torchtyping import TensorType
from typing import List

class Solution:
    def encode(self, sentance: str, ids: dict) -> list[float] :
        res = []
        for word in sentance.split():
            res.append(ids[word])
        return torch.tensor(res, dtype=torch.float32)

    
    def get_dataset(self, positive: List[str], negative: List[str]) -> TensorType[float]:
        # 1. Build vocabulary: collect all unique words, sort them, assign integer IDs starting at 1
        # 2. Encode each sentence by replacing words with their IDs
        # 3. Combine positive + negative into one list of tensors
        # 4. Pad shorter sequences with 0s using nn.utils.rnn.pad_sequence(tensors, batch_first=True)
       sentances = positive + negative
       unique_words = sorted(set(word for sentance in sentances for word in sentance.split()))
       ids = {word: i for i,word in enumerate(unique_words, start=1)}

       final =[self.encode(sentence, ids) for sentence in sentances]
       final = nn.utils.rnn.pad_sequence(final, batch_first=True)
       return final





