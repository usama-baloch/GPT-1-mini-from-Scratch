import sys
import torch
from tokenizers import Tokenizer

import config
from model import build_model
from validate import get_device


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.8, top_k=40):
    """Extend `idx` (1, T) by `max_new_tokens` sampled tokens."""
    model.eval()

    for _ in range(max_new_tokens):
        # the model only sees the last CONTEXT_LENGTH tokens
        idx_cond = idx[:, -config.CONTEXT_LENGTH:]

        logits, _ = model(idx_cond)                 
        logits = logits[:, -1, :] / temperature     

        if top_k is not None:

            # keep only the top_k highest scores, everything else can't be picked
            top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < top_values[:, [-1]]] = float("-inf")

        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)   
        idx = torch.cat([idx, next_id], dim=1)

    return idx


if __name__ == "__main__":
    
    prompt = sys.argv[1] if len(sys.argv) > 1 else "ROMEO:"
    max_new_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    temperature = float(sys.argv[3]) if len(sys.argv) > 3 else 0.8
    top_k = int(sys.argv[4]) if len(sys.argv) > 4 else 40

    device = get_device()


    model = build_model().to(device)
    ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    tokenizer = Tokenizer.from_file(ckpt["tokenizer_path"])
    print(f"loaded checkpoint from step {ckpt['step']} (val loss {ckpt['val_loss']:.4f})\n")

    ids = tokenizer.encode(prompt).ids
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out = generate(model, idx, max_new_tokens, temperature, top_k)

    print(tokenizer.decode(out[0].tolist()))