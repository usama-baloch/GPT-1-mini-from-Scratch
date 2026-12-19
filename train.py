import torch
import math
import time

import config

from dataset import prepare_datasets
from model import build_model

from validate import evaluate, get_device

def get_lr(step):

    if step <= config.WARMUP_STEPS:
        return config.LEARNING_RATE * step / config.WARMUP_STEPS
    progress = (step - config.WARMUP_STEPS) / (config.MAX_STEPS - config.WARMUP_STEPS)
    progress = min(progress, 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.MIN_LR + cosine * (config.LEARNING_RATE - config.MIN_LR)



def make_optimizer(model):
    # weight decay only on matrices (linear weights, embeddings),
    # not on biases and LayerNorm parameters
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": config.WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.LEARNING_RATE, betas=(0.9, 0.95))


def infinite(loader):
    """Yield batches forever, starting a new shuffled epoch when one ends."""
    while True:
        for batch in loader:
            yield batch


def train(model, train_loader, val_loader, device):

    optimizer = make_optimizer(model)
    batches = infinite(train_loader)

    best_val = float("inf")
    bad_evals = 0
    running = torch.zeros((), device=device)
    t0 = time.time()

    model.train()
    for step in range(1, config.MAX_STEPS + 1):

        lr = get_lr(step)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = next(batches)
        x, y = x.to(device), y.to(device)

        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
        optimizer.step()

        running += loss.detach()

        if step % config.LOG_INTERVAL == 0:
            avg = running.item() / config.LOG_INTERVAL
            running.zero_()
            print(f"step {step:5d} | train loss {avg:.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s")

        if step % config.EVAL_INTERVAL == 0 or step == config.MAX_STEPS:
            val_loss = evaluate(model, val_loader, device, config.EVAL_BATCHES)
            print(f"  >> step {step} | val loss {val_loss:.4f} | perplexity {math.exp(val_loss):.1f}")

            if val_loss < best_val:
                best_val = val_loss
                bad_evals = 0
                torch.save({"model": model.state_dict(), "step": step, "val_loss": val_loss, "tokenizer_path": config.TOKENIZER_PATH},
                           config.CHECKPOINT_PATH)
                print("  >> new best, checkpoint saved")
            else:
                bad_evals += 1
                if bad_evals >= config.PATIENCE:
                    print(f"  >> no improvement for {config.PATIENCE} evals, stopping early")
                    break

    return best_val


def main():
    torch.manual_seed(config.SEED)
    device = get_device()
    print("device:", device)

    train_loader, val_loader = prepare_datasets()
    model = build_model().to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    best_val = train(model, train_loader, val_loader, device)
    print(f"done. best val loss {best_val:.4f}")


if __name__ == "__main__":
    main()
