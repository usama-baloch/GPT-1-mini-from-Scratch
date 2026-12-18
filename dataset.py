import torch
from torch.utils.data import Dataset, DataLoader
import config 

from tokenizer import bpe_tokenizer

class ShakespeareDataset(Dataset):

    def __init__(self, token_ids, context_length):

        self.token_ids = token_ids
        self.context_length = context_length


    def __len__(self):
        return len(self.token_ids) - self.context_length

    def __getitem__(self, index):

        # input sequence (16, seq_len)
        x = self.token_ids[index: index + self.context_length]

        # output sequence shifted by one token (16, seq_len)
        y = self.token_ids[index + 1: index + self.context_length + 1]

        return x, y


def prepare_datasets():

    # Load raw text
    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    split_index =  int(len(text) * config.TRAIN_SPLIT)

    train_text = text[:split_index]
    validation_text = text[split_index:]

    tokenizer = bpe_tokenizer(train_text)

    train_ids = tokenizer.encode(train_text).ids
    validation_ids = tokenizer.encode(validation_text).ids

    train_ids = torch.tensor(train_ids, dtype=torch.long)
    validation_ids = torch.tensor(validation_ids, dtype=torch.long)


    train_dataset = ShakespeareDataset(train_ids, config.CONTEXT_LENGTH)
    validation_dataset = ShakespeareDataset(validation_ids, config.CONTEXT_LENGTH)

    train_loader = DataLoader(train_dataset,
                            batch_size = config.BATCH_SIZE, 
                            shuffle = True,
                            drop_last = True)

    validation_loader = DataLoader(validation_dataset,
                                batch_size = config.BATCH_SIZE,
                                shuffle = False,
                                drop_last = True)

    print("Training samples:", len(train_dataset))
    print("Validation samples:", len(validation_dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))

    return train_loader, validation_loader


if __name__ == "__main__":

    train_loader, val_loader = prepare_datasets()

    x, y = next(iter(train_loader))

    assert torch.equal(x[0][1:], y[0][:-1])

    print("Input Shape: ", x.shape)
    print("Output Shape: ", y.shape)

    print("Input Data: ", x[0])
    print("Output Data: ", y[0])


