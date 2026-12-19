import torch
import torch.nn as nn
import torch.nn.functional as F

import math
import config

class InputEmbeddingLayer(nn.Module):

    def __init__(self, d_model, context_length, vocab_size, dropout):
        super().__init__()

        self.d_model = d_model
        self.vocab_size = vocab_size
        self.drop_out = nn.Dropout(dropout)

        self.embedding = nn.Embedding(vocab_size, d_model) # 4000, 256

        self.pos_embedding = nn.Embedding(context_length, d_model)

        # GPT-1 initialises weights from N(0, 0.02)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embedding.weight, mean=0.0, std=0.02)

    def forward(self, x):

        _, tokens = x.shape

        positions = torch.arange(tokens, device=x.device) # (Tokens, ) (256, )

        x = self.embedding(x) # convert (16, 256) -> (16, 256, 256)
        x_pos = self.pos_embedding(positions) # (256, 256)

        return self.drop_out(x + x_pos) # (16, 256, 256) + (256, 256) => (16, 256, 256)


class LayerNormalization(nn.Module):

    def __init__(self, d_model, ep = 10**-6):
        super().__init__()

        self.epsilon = ep
        self.alpha = nn.Parameter(torch.ones(d_model)) # Multiplied
        self.bias = nn.Parameter(torch.zeros(d_model)) # Added 

    def forward(self, x):
        mean = x.mean(dim = -1 , keepdim=True)  # take the mean of every token's so B, T, d_model size of mean. 
        std = x.std(dim = -1, keepdim = True)

        return (self.alpha * ( x - mean )) / (std + self.epsilon) + self.bias
        

class MultiHeadAttention(nn.Module):

    def __init__(self, d_model, h, context_length, dropout, resi_dropout):
        super().__init__()


        self.d_model = d_model
        self.heads = h 
        self.dropout = nn.Dropout(dropout)
        self.resi_dropout = nn.Dropout(resi_dropout)
        assert d_model % h == 0

        self.head_dim = d_model // h # 256 // 8 => 32 (8 heads)

        self.w_q = nn.Linear(d_model, d_model) # size of (256, 256) for Q
        self.w_k = nn.Linear(d_model, d_model) # for k
        self.w_v = nn.Linear(d_model, d_model) # for v

        self.w_0 = nn.Linear(d_model, d_model) # for resultant concat heads.

        # for masked multi head: lower-triangular matrix of ones: row i may look at columns 0..i 
        mask = torch.tril(torch.ones(context_length, context_length))
        self.register_buffer("mask", mask.view(1, 1, context_length, context_length))


    @staticmethod
    def attention(query, key, value, mask, dropout):

        head_dim = query.shape[-1]
        d_model = query.shape[-2]

        attention_scores = query @ key.transpose(-2, -1) / math.sqrt(head_dim) # (B, H, T, T) ==> (16, 8, 256, 256)

        # every token only attend to previous token, not future tokens so we will hide them.
        attention_scores = attention_scores.masked_fill(mask[:, :, :d_model, :d_model] == 0, float("-inf"))
        attention_scores = attention_scores.softmax(dim = -1) # (B, H, T, T)

        if dropout is not None:
            attention_scores = dropout(attention_scores)

        return (attention_scores @ value), attention_scores
    

    def forward(self, q, k, v):

        # calculating masked multi head attention
        query = self.w_q(q) # (16, 256, 256) x (256, 256) => (16, 256, 256)
        key = self.w_k(k) # same
        value = self.w_v(v) # same

        # we want to divide the query, key and value into small heads so every head can see the whole sentences for every batch. 
        # we gonna divide the dimension of every token so we keep the batch and sequence (context_length)

        query = query.view(query.shape[0], query.shape[1], self.heads, self.head_dim).transpose(1, 2) # (16, 8, 256, 128) (B, H, T, hd)
        key = key.view(key.shape[0], key.shape[1], self.heads, self.head_dim).transpose(1, 2) # (B, H, T, hd)
        value = value.view(value.shape[0], value.shape[1], self.heads, self.head_dim).transpose(1, 2) # (B, H, T, hd)

        x, self.attention_scores = MultiHeadAttention.attention(query, key, value, self.mask, self.dropout) # (B, H, T, hd)

        # (B, H, T, hd) ==> (B, T, H, hd) ==> (B, T, d_model) (16, 256, 256) back to original.
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.heads * self.head_dim)

        self.out = self.w_0(x)

        return self.resi_dropout(self.out)


class ResidualConnection(nn.Module):

    def __init__(self, d_model, dropout):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.norm = LayerNormalization(d_model)

    def forward(self, x, previous_layer):
        return self.norm(x + self.dropout(previous_layer(x)))


class FeedForwardLayer(nn.Module):
    
    def __init__(self, d_model, dropout):
        super().__init__()

        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)

        self.linear_1 = nn.Linear(self.d_model, 4 * self.d_model)
        self.gelu = nn.GELU()
        self.linear_2 = nn.Linear(4 * self.d_model, self.d_model)

        
    def forward(self, x):
        x = self.gelu(self.linear_1(x))
        x = self.linear_2(x)
        return self.dropout(x)
        

class TransformerBlock(nn.Module):
    def __init__(self, context_length, d_model, heads, dropout, resi_dropout):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.attention = MultiHeadAttention(d_model, heads, context_length, dropout, resi_dropout)
        self.residual_block = ResidualConnection(d_model, dropout)
        self.ffn = FeedForwardLayer(d_model, dropout)


    def forward(self, x):
        # (B, T, d_model) ==> (16, 256, 256)
        out = self.residual_block(x, lambda t: self.attention(t, t, t))
        out = self.residual_block(out, self.ffn)

        return out


class GPT(nn.Module):

    def __init__(self, context_length, vocab_size, d_model, h, n_layers, dropout, resi_dropout):
        super().__init__()

        # ids -> vectors (token embedding + position embedding + dropout)
        self.embedding_layer = InputEmbeddingLayer(d_model, context_length, vocab_size, dropout)

        # the stack of transformer blocks 
        self.transformer_blocks = nn.ModuleList([TransformerBlock(context_length, d_model, h, dropout, resi_dropout) for _ in range(n_layers)])

        # one score per vocabulary token. probabilities of every token in vocab.
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

        self.lm_head.weight = self.embedding_layer.embedding.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)


    def forward(self, x, ground_truth = None):

        x = self.embedding_layer(x) # x = (16, 256) => (16, 256, 256)

        for blocks in self.transformer_blocks:
            x = blocks(x) # (B, T, d_model) ==> (16, 256, 256)

        logits = self.lm_head(x) # (B, T, vocab_size) ==> (16, 256, 4000)

        loss = None
        if ground_truth is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), # (B * T, vocab_size)
                ground_truth.view(-1) # (B * T, )
            )

        return logits, loss
    
def build_model():

    return GPT(
        config.CONTEXT_LENGTH,
        config.VOCAB_SIZE,
        config.N_EMB,
        config.N_HEAD,
        config.N_LAYER,
        config.DROPOUT,
        config.RESI_DROPOUT
    )