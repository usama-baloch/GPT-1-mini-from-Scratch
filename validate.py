import math
import sys
import torch

from model import build_model
from dataset import prepare_datasets
import config


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, max_batches=None):

    # it will turn off the dropout
    model.eval()                       

    total_loss, n_batches = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item()
        n_batches += 1

    # back to training mode
    model.train()                      
    return total_loss / n_batches


if __name__ == "__main__":

    max_batches = int(sys.argv[1]) if len(sys.argv) > 1 else None
    device = get_device()

    _, val_loader = prepare_datasets()

    model = build_model().to(device)
    ckpt = torch.load(config.CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"loaded checkpoint from step {ckpt['step']}")

    val_loss = evaluate(model, val_loader, device, max_batches)
    print(f"validation loss: {val_loss:.4f} | perplexity: {math.exp(val_loss):.1f}")
