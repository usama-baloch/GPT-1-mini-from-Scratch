import math
import torch

import config
from dataset import prepare_datasets
from model import build_model
from train import train
from validate import evaluate, get_device


def main(final_batches=None):
    torch.manual_seed(config.SEED)
    device = get_device()
    print("device:", device)

    # 1. data (the tokenizer is trained once here)
    train_loader, val_loader , val_chars_per_token = prepare_datasets()

    model = build_model().to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    train(model, train_loader, val_loader, device)

    # reload the best checkpoint
    ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])

    # validate on the full validation split
    val_loss = evaluate(model, val_loader, device, final_batches)

    # same measurement on 100 random training batches, for comparison
    train_loss = evaluate(model, train_loader, device, 100)

    print(f"train loss      : {train_loss:.4f} | perplexity {math.exp(train_loss):.1f}")
    print(f"validation loss : {val_loss:.4f} | perplexity {math.exp(val_loss):.1f}")
    print(f"validation loss per char per token: {val_loss / val_chars_per_token:.2f}")
    print(f"gap (val - train): {val_loss - train_loss:.4f}")

    with open("results.csv", "a") as f:
        f.write(f"{config.RUN_NAME},{ckpt['step']},{val_loss:.4f},{train_loss:.4f},{val_loss-train_loss:.4f}\n")
    

if __name__ == "__main__":
    main()
