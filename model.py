import math
import torch
import torch.nn as nn

class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model = 512, max_len = 5000):
        super(Embeddings, self).__init__()

        self.d_model = d_model

        self.lookup = nn.Embedding(vocab_size, self.d_model)

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1)

        div_term = 10000 ** (torch.arange(0, self.d_model,2) / self.d_model)
        
        pe[:, 0::2] = torch.sin(pos / div_term)
        pe[:, 1::2] = torch.cos(pos / div_term)

        # saves pe as a tensor inside the model (so we can use self.pe later safely without the optimizer trying to update it)
        self.register_buffer('pe', pe.unsqueeze(0))
        self.dropout = nn.Dropout(p=0.1)
    def forward(self, x):
        seq_len = x.size(1)
        embeddings = self.lookup(x) * math.sqrt(self.d_model)

        embeddings = embeddings + self.pe[:, :seq_len, :]
        embeddings = self.dropout(embeddings)
        return embeddings


class Attention(nn.Module):
    def __init__(self, d_model = 512, num_heads = 8):
        super().__init__()
        self.d_model = d_model
        self.d_k = d_model // num_heads
        self.num_heads = num_heads
        
        self.W_Q = nn.Linear(self.d_model, self.num_heads * self.d_k)
        self.W_K = nn.Linear(self.d_model, self.num_heads * self.d_k)
        self.W_V = nn.Linear(self.d_model, self.num_heads * self.d_k)

        self.softmax = nn.Softmax(dim = -1)
        
    def forward(self, x, kv_input = None, mask = None):

        if kv_input is None: # meaning we perform self attention
            kv_input = x

        batch_size, seq_len_q, _ = x.shape
        seq_len_kv = kv_input.size(1)
        
        # After W_Q: ex: (2, 3, 512) -> (2, 3, 8*64) = (2, 3, 512)
        # Then view() reshapes to separate heads
        # Shape: (2, 3, 8, 64)
        # We want each attention head to process different parts of the feature space independently
        Q = self.W_Q(x).view(batch_size, seq_len_q, self.num_heads, self.d_k)
        K = self.W_K(kv_input).view(batch_size, seq_len_kv, self.num_heads, self.d_k)
        V = self.W_V(kv_input).view(batch_size, seq_len_kv, self.num_heads, self.d_k)
        #We want each attention head to process different parts of the feature space independently.
         # (2, 3, 8, 64) -> (2, 8, 3, 64)
        Q = Q.transpose(1,2)
        K = K.transpose(1,2)
        V = V.transpose(1,2)
        # (uses @ instead of * for matrix multiplication)
        # torch.transpose(K,-2,-1) always use (-2, -1) in transpose for safety 
        scores = Q @ torch.transpose(K,-2,-1)
        scores = scores / math.sqrt(self.d_k)

        if mask is not None:
            scores = scores + mask
        
        attention = self.softmax(scores) @ V
        # contiguous makes the .view work after transposing 
        attention = attention.transpose(1,2).contiguous()
        attention = attention.view(batch_size, seq_len_q, self.num_heads * self.d_k) 

        
        return attention


class FFN(nn.Module):
    def __init__(self, d_model = 512, d_ff = 2048):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.linear1(x))
        x = self.linear2(x)

        return x        


class EncoderLayer(nn.Module):
    def __init__(self, d_model = 512):
        super().__init__()
        self.d_model = d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model = d_model)
        self.attention = Attention(d_model = d_model)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
    def forward(self, x):
        x = self.ln1(x + self.dropout1(self.attention(x)))
        x = self.ln2(x + self.dropout2(self.ffn(x)))

        return x

class Encoder(nn.Module):
    def __init__(self, num_layers = 6, d_model = 512):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(d_model) for _ in range(num_layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)

        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model = 512):
        super().__init__()
        self.mha = Attention(d_model = d_model)
        self.cross_att = Attention(d_model = d_model)
        self.ffn = FFN(d_model = d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ln3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
        self.dropout3 = nn.Dropout(p=0.1)
    def forward(self, x, encoder_output, mask = None):
        x = self.ln1(x + self.dropout1(self.mha(x, mask=mask)))
        x = self.ln2(x + self.dropout2(self.cross_att(x, kv_input = encoder_output)))
        x = self.ln3(x + self.dropout3(self.ffn(x)))
        return x        

class Decoder(nn.Module):
    def __init__(self, d_model = 512, num_layers = 6):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(d_model) for _ in range(num_layers)])

    def forward(self, x, encoder_output):
        seq_len = x.size(1)
        mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal = 1).to(x.device)
        
        for layer in self.layers:
            x = layer(x, encoder_output, mask)

        return x
    
class Transformer(nn.Module): # Emulates the paper
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model = 512):
        super().__init__()
        self.embeddingsEnc = Embeddings(src_vocab_size)
        self.embeddingsDec = Embeddings(tgt_vocab_size)
        self.encoder = Encoder(d_model= d_model)
        self.decoder = Decoder(d_model= d_model)
        self.linear = nn.Linear(d_model, tgt_vocab_size)

    def forward(self, src, tgt):
        src = self.embeddingsEnc(src)
        encoder_output = self.encoder(src)

        tgt = self.embeddingsDec(tgt)
        decoder_output = self.decoder(tgt, encoder_output)

        logits = self.linear(decoder_output)

        return logits
    
class GPTBlock(nn.Module): # For training a gpt like clone 
    def __init__(self, d_model = 512):
        super().__init__()
        self.mha = Attention(d_model=d_model)
        self.ffn = FFN(d_model=d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
    def forward(self, x, mask = None):
        x = self.ln1(x + self.dropout1(self.mha(x, mask=mask)))
        x = self.ln2(x + self.dropout2(self.ffn(x)))
        return x        

class GPT(nn.Module):
    def __init__(self, tgt_vocab_size, d_model = 512, num_layers = 6):
        super().__init__()
        self.layers = nn.ModuleList([GPTBlock(d_model) for _ in range(num_layers)])
        
        self.embeddings = Embeddings(tgt_vocab_size, d_model=d_model)
        self.linear = nn.Linear(d_model, tgt_vocab_size)
        
    def forward(self, tgt):
        seq_len = tgt.size(1)
        mask = torch.triu(torch.full((seq_len, seq_len), float('-inf')), diagonal = 1).to(tgt.device)

        x = self.embeddings(tgt)
        
        for layer in self.layers:
            x = layer(x, mask)
            
        x = self.linear(x)
        return x
    
class BertBlock(nn.Module):
    def __init__(self, d_model = 512):
        super().__init__()
        self.d_model = d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model=d_model)
        self.attention = Attention(d_model=d_model)
        self.dropout1 = nn.Dropout(p=0.1)
        self.dropout2 = nn.Dropout(p=0.1)
        
    def forward(self, x):
        x = self.ln1(x + self.dropout1(self.attention(x)))
        x = self.ln2(x + self.dropout2(self.ffn(x)))

        return x

class Encoder(nn.Module):
    def __init__(self,src_vocab_size, num_layers = 6, d_model = 512):
        super().__init__()
        self.layers = nn.ModuleList([BertBlock(d_model) for _ in range(num_layers)])
        self.embeddings = Embeddings(src_vocab_size, d_model=d_model)

    def forward(self, src):
        x = self.embeddings(src)
        for layer in self.layers:
            x = layer(x)

        return x