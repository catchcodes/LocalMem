import ray
import numpy as np
from typing import List
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import config as localmem_config
from utils.embedding import EmbeddingModel


@ray.remote(num_gpus=1)
class EmbeddingActor:
    def __init__(self):
        print(f"[EmbeddingActor] Initializing on GPU {ray.get_gpu_ids()}")
        self.embedding_model = EmbeddingModel(config=localmem_config)
        self.dimension = localmem_config.EMBEDDING_DIMENSION
        print(f"[EmbeddingActor] Model loaded, dimension: {self.dimension}")
    
    def get_dimension(self) -> int:
        return self.dimension
    
    def encode(self, texts: List[str], is_query: bool = False) -> np.ndarray:
        return self.embedding_model.encode(texts, is_query=is_query)
    
    def encode_single(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.embedding_model.encode_single(text, is_query=is_query)
    
    def encode_documents(self, documents: List[str]) -> np.ndarray:
        return self.embedding_model.encode_documents(documents)
    
    def encode_query(self, queries: List[str]) -> np.ndarray:
        return self.embedding_model.encode_query(queries)
    