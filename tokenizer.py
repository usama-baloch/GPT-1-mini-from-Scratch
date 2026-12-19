from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.trainers import BpeTrainer

import config

def bpe_tokenizer(data):

    # initialization of Empty Tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))

    # How text is initially split into units
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

    # How token IDs are converted back to text
    tokenizer.decoder = ByteLevelDecoder()

    # Define BPE Trainer
    trainer = BpeTrainer(
        vocab_size=config.VOCAB_SIZE,
        min_frequency=2,
        special_tokens = ["[UNK]", "[PAD]", "[EOS]", "[BOS]"]
    )

    # Train on the dataset
    tokenizer.train_from_iterator(
        [data],
        trainer = trainer
    )

    # saving the trained tokenizer
    tokenizer.save(config.TOKENIZER_PATH)

    # test encoding
    text = "ROMEO: But, soft! what light through yonder window breaks?"

    encoded = tokenizer.encode(text)

    print("Original Text: ", text)
    print("Tokens: ", encoded.tokens)
    print("IDS: ", encoded.ids)

    # test decoding
    decoded = tokenizer.decode(encoded.ids)

    print("Decoded Text: ", decoded)


    return tokenizer
