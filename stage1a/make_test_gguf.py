"""Generate a tiny random-weight Llama-arch GGUF for pipeline testing."""
import os, sys

import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "llama.cpp", "gguf-py"))

import numpy as np
import gguf

tokens = ["<unk>", "<s>", "</s>"]
types = [gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL]
for b in range(256):
    tokens.append(f"<0x{b:02X}>")
    types.append(gguf.TokenType.BYTE)
VOCAB = len(tokens)
scores = np.zeros(VOCAB, dtype=np.float32)

EMBED = 64
HEADS = 8
HEADS_KV = 1
HEAD_DIM = EMBED // HEADS
FFN = 176
BLOCKS = 1
CTX = 256

OUT = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "models", "max-test-260k.gguf"))
os.makedirs(os.path.dirname(OUT), exist_ok=True)

rng = np.random.default_rng(42)

writer = gguf.GGUFWriter(
    OUT, "llama"
)
writer.add_name("max-test-260k")
writer.add_description("Tiny random-weight test model for LEO stage 1A pipeline validation")
writer.add_architecture()
writer.add_context_length(CTX)
writer.add_embedding_length(EMBED)
writer.add_block_count(BLOCKS)
writer.add_feed_forward_length(FFN)
writer.add_head_count(HEADS)
writer.add_head_count_kv(HEADS_KV)
writer.add_rope_dimension_count(HEAD_DIM)
writer.add_layer_norm_rms_eps(1e-5)
writer.add_vocab_size(VOCAB)
writer.add_tokenizer_model("llama")
writer.add_token_list(tokens)
writer.add_token_scores(scores.tolist())
writer.add_token_types(types)
writer.add_add_bos_token(True)
writer.add_add_eos_token(False)
writer.add_bool("llama.attention.use_rope", True)

def t(name, shape):
    writer.add_tensor(name, rng.standard_normal(shape[::-1], dtype=np.float32) * 0.02)

t("token_embd.weight", (EMBED, VOCAB))
for b in range(BLOCKS):
    p = f"blk.{b}."
    t(p + "attn_norm.weight", (EMBED,))
    t(p + "attn_q.weight", (EMBED, HEADS * HEAD_DIM))
    t(p + "attn_k.weight", (EMBED, HEADS_KV * HEAD_DIM))
    t(p + "attn_v.weight", (EMBED, HEADS_KV * HEAD_DIM))
    t(p + "attn_output.weight", (HEADS * HEAD_DIM, EMBED))
    t(p + "ffn_norm.weight", (EMBED,))
    t(p + "ffn_gate.weight", (EMBED, FFN))
    t(p + "ffn_down.weight", (FFN, EMBED))
    t(p + "ffn_up.weight", (EMBED, FFN))
t("output_norm.weight", (EMBED,))
t("output.weight", (EMBED, VOCAB))

writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_tensors_to_file()
writer.close()
print("written models/max-test-260k.gguf")
