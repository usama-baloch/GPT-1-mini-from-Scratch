CONTEXT_LENGTH = 256
BATCH_SIZE = 16
TRAIN_SPLIT = 0.90

VOCAB_SIZE = 4000
DROPOUT = 0.1
RESI_DROPOUT=0.2
N_EMB = 256
N_HEAD = 8
N_LAYER = 5


# training
MAX_STEPS = 5000
LEARNING_RATE = 5e-4
MIN_LR = 5e-5
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
LOG_INTERVAL = 50
EVAL_INTERVAL = 250
EVAL_BATCHES = 100     # validation batches per periodic check (None = all)
PATIENCE = 5           # stop after this many evals without improvement
CHECKPOINT_PATH = "best_model.pt"
SEED = 1337
