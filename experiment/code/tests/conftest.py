import pytest
import torch
from transformers import Qwen3Config,Qwen3ForCausalLM


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(1729)
    config=Qwen3Config(vocab_size=32,hidden_size=32,intermediate_size=64,
                      num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,
                      head_dim=8,max_position_embeddings=256,attention_dropout=0.0)
    return Qwen3ForCausalLM(config).eval()

