import torch
import torch.nn as nn
import math
import numpy as np

### According to paper
# d_model = 512
# N = 6 for encoder and decoder (i.e 6 layers for each block)
# no. of heads = 8
# d_ff = 2048
# Original paper used byte pair encoding and  so we're able to share the input/ouput embedding blocks
#TODO: Input and output embedding blocks share the same weights?
#    Ans (maybe): It might be the input and output embeddings of the decoder block.
# The embedding weights are multiplied by d_model^.5
# TODO: So for now unify the embedding blocks but later on see what happens when i seperate them. 
#       Does the model performs just as well?
# Question: Why are the weights multiplied by d_model^.5. Aren't the weights supposed to be trained?
# The paper uses word-piece encoding

class PositionalEncodingBlock(nn.Module):
    def __init__(self, d_model: int, seq_len: int, dropout: float):
        super().__init__()
        # We only need dropout as there is no learning for
        # Positional Encoding
        self.dropout = nn.Dropout(dropout)

        positional_encoding = torch.zeros(seq_len, d_model)
        # convert it to column vector for outer product
        pos = torch.arange(0, seq_len, dtype=float).unsqueeze(1) #[seq_len, 1]
        two_i = torch.arange(0, d_model, 2, dtype=float) # [d_model/2]
        exponential = torch.exp(two_i * (-math.log(10_000)/ d_model)) # I think broadcasting is done here

        # [seq_len, 1] x [1, d_model/2] = [seq_len, d_model/2]
        positional_encoding[:, 0::2] = torch.sin(pos * exponential)
        positional_encoding[:, 1::2] = torch.cos(pos * exponential)

        # Create the batch dimension for python broadcast
        # [1, seq_len, d_model]
        positional_encoding = positional_encoding.unsqueeze(0)

        # Use register buffer to save positional_encoding when the
        # model is exported in disk.
        self.register_buffer("positional_encoding", positional_encoding)

    def forward(self, x: torch.Tensor) : 
        # Add the positional encoding with the embeddings.
        # What if the sequence length is different from the one used during initialization? Do we pad it then?
        x = x + self.positional_encoding.requires_grad_(False)
        return self.dropout(x)



class MaskedMultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, head: int):
        super().__init__()
        self.d_model = d_model
        self.head = head

        self.d_k = d_model // head

        self.Wq = nn.Linear(d_model, d_model, bias = False)
        self.Wk = nn.Linear(d_model, d_model, bias = False)
        self.Wv = nn.Linear(d_model, d_model, bias = False)

        self.Wo = nn.Linear(d_model, d_model, bias = False)

    # TODO: Make this function inline
    def attention(self, q, k, v, mask):
        # Multiply query and key transpose
        # (batch, head, seq_len, d_k) @ (batch, head, d_k, seq_len)
        # = [seq_len, d_k] @ [d_k, seq_len] = [seq_len, seq_len]
        # = (batch, head, seq_len, seq_len)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_k)

        if mask is not None:
            # Whereever mask is zero fill with ver small value and not None
            # Wait why not fill with -inf? Because softmax will make it zero anyway. Ans: To avoid Nan?
            # TODO: The paper sets it to -inf for the entries being masked
            scores.masked_fill_(mask == 0, float("-inf"))
        # (batch, head, seq_len, seq_len)
        # dim=-1 is seq_len
        scores = torch.softmax(scores, dim=-1)

        # (batch, head, seq_len, seq_len) @ (batch, head, seq_len, d_model)
        # (seq_len, seq_len) @ (seq_len, d_model) = (seq_len, d_model)
        # -> (batch, head, seq_len, d_model)
        return (scores @ v)# Question: What does v look like? What do the rows and columns represent? Is there any correspondence between the rows and columns of v and the rows and columns of q and k?

    # Aren't the values q,k,v derived from the same input? So why do we need to pass them separately? Ans: Because in encoder-decoder attention, q comes from decoder and k,v come from encoder. So they are not the same. But in self-attention, they are the same. So we can pass the same input for q,k,v in self-attention.
    def forward(self, q, k, v, mask):
        query = self.Wq(q)
        key = self.Wk(k)
        value = self.Wv(v)

        # Attention head on embedding dimension and not on the sequence or batch dimension
        # (batch, seq_len, d_model) --> (batch, seq_len, h, d_k)
        query = query.view(query.shape[0], query.shape[1], self.head, self.d_k)
        # All the calculations happens between (seq_len, d_k)
        # So need to take transpose of h and seq_len.
        # (batch, seq_len, h, d_k) --> (batch, h, seq_len, d_k)
        query = query.transpose(1, 2)

        # Sameway in one line
        key = key.view(key.shape[0], key.shape[1], self.head, self.d_k).transpose(1, 2)
        value = value.view(value.shape[0], value.shape[1], self.head, self.d_k).transpose(1, 2)

        #Calculate attention scores
        x = self.attention(query, key, value, mask)

        # Now need to merge head & d_k to d_model
        x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.head * self.d_k)

        # Question: Why are we multiplying by Wo? What does this transform the output to?
        # Ans: (By AI -->) This is a linear transformation to project the concatenated output of all heads back to the original d_model dimension. Each head captures different features, and this linear layer combines them into a single representation.
        # Still don't understand the answer
        return self.Wo(x)

class FeedForwardBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # Defualt d_ff was 2048 in the paper. But we can use any value. It is a hyperparameter.
        # Question: Guessing d_ff is supposed to be larger than d_model. So that the model can learn more complex representations. But why is it larger? Why not smaller? 
        # Ans: (By AI -->) If d_ff is smaller than d_model, then the model will have less capacity to learn complex representations. If d_ff is larger than d_model, then the model will have more capacity to learn complex representations. But if d_ff is too large, then the model will overfit. So we need to find a balance between model capacity and overfitting.
        # Question : What would happen if we don't project it into d_ff? 
        
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.linear2(x)
        return x

class LayerNormalizationBlock(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()

        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.zeros(1))
    # Question: This seems to be getting the mean along the embedding dimension. So the mean and std will be different for each token in the sequence. Is that correct? 
    # Ans: (By AI -->) Yes, that is correct. The mean and std are computed for each token across the embedding dimension, allowing for normalization of each token's representation independently.
    # I don't understand this answer. Why do we need to normalize each token's representation independently?
    # Ans: (By AI -->) Normalizing each token's representation independently helps stabilize the training process and ensures that the model can learn effectively from the input data. It prevents any single token from dominating the learning process due to scale differences, allowing for better convergence and generalization.
    # Would having a good tokenizer help with this? Ans: (By AI -->) Yes, having a good tokenizer can help with this. A good tokenizer can produce more meaningful and consistent token representations, which can lead to better normalization and overall model performance. It can also help reduce the variance in token representations, making normalization more effective.
    # So why would we need this if we have a good tokenizer? Ans: (By AI -->) Even with a good tokenizer, the representations of tokens can still vary in scale and distribution due to the nature of the input data and the model's learning process. Layer normalization helps mitigate these variations, ensuring that the model can learn effectively regardless of the tokenization quality. It provides an additional layer of stability and consistency in the training process.

    # TODO: Learn how layer normaliztion improves model's learning and generalization. Also learn how it is different from batch normalization and why it is preferred in transformers.
    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)

        return self.alpha * (x - mean) / (std + self.eps) + self.beta

class SkipConnectionBlock(nn.Module):
    def __init__(self, dropout: float):
        super().__init__()

        self.dropout = nn.Dropout(dropout)
        self.layer_norm_block = LayerNormalizationBlock()

    def forward(self, x, prev_layer):
        prev_layer_out = self.dropout(prev_layer(x))
        # TODO: Try pre-layer normalization (i.e inputs are normalized instead of outputs)
        #       once I get this working
        return self.layer_norm_block(prev_layer_out + x)


class EncoderBlock(nn.Module):
    def __init__(self, 
                 d_model : int,
                 head : int,
                 d_ff : int,
                 dropout : float):
        super().__init__()
        self.attention_block = MaskedMultiHeadSelfAttention(d_model, head)
        self.ff_block = FeedForwardBlock(d_model, d_ff)

        self.skip_connections = nn.ModuleList([SkipConnectionBlock(dropout) for _ in range(2)])


    def forward(self, x, mask):
        x = self.skip_connections[0](x, lambda x: self.attention_block(x, x, x, mask))
        x = self.skip_connections[1](x, self.ff_block)
        return x


class EncoderSequenceBlock(nn.Module):
    def __init__(self,
                 no_of_blocks : int,
                 d_model : int,
                 head : int,
                 d_ff : int,
                 dropout : float,):
        super().__init__()
        self.encoder_blocks = nn.ModuleList([EncoderBlock(d_model,head,d_ff,dropout) for _ in range(no_of_blocks)])
        self.norm = LayerNormalizationBlock()

    # TODO: Try pre-layer normalization (i.e inputs are normalized instead of outputs)
    #       once I get this working
    def forward(self, x, mask):
        for encoder_block in self.encoder_blocks:
            x = encoder_block(x,mask)
        return x




class DecoderBlock(nn.Module):
    def __init__(self,
                 d_model : int,
                 head : int,
                 d_ff : int,
                 dropout : float):
        super().__init__()
        self.attention_block = MaskedMultiHeadSelfAttention(d_model, head)
        self.cross_attention_block = MaskedMultiHeadSelfAttention(d_model, head)
        self.ff_block = FeedForwardBlock(d_model, d_ff)

        self.skip_connections = nn.ModuleList([SkipConnectionBlock(dropout) for _ in range(3)])

    def forward(self, x, last_encoder_block_output, src_mask, tgt_mask):
        x = self.skip_connections[0](x, lambda x: self.attention_block(x,x,x,tgt_mask))
        x = self.skip_connections[1](x, lambda x: self.cross_attention_block(x, last_encoder_block_output, last_encoder_block_output, src_mask))
        x = self.skip_connections[2](x, self.ff_block)
        return x

class DecoderSequenceBlock(nn.Module):
    def __init__(self,
                 no_of_blocks : int,
                 d_model : int,
                 head : int,
                 d_ff : int,
                 dropout : float):
        super().__init__()
        self.decoder_blocks = nn.ModuleList([DecoderBlock(d_model,head,d_ff,dropout) for _ in range(no_of_blocks)])

        # TODO: Use when trying pre-layer normalization
        # self.norm = LayerNormalizationBlock()

    def forward(self, x, encoder_output, src_mask, tgt_mask):
        for decoder_block in self.decoder_blocks:
            x = decoder_block(x, encoder_output, src_mask, tgt_mask)
        return x


class IOEmbeddingBlock(nn.Module):
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.vocab_size = vocab_size

    def forward(self, x):
        # Why is the embedding multiplied by sqrt(d_model)? 
        # Ans: (By AI -->) The multiplication by sqrt(d_model) is a scaling factor that helps to stabilize the gradients during training. It ensures that the variance of the embeddings remains consistent, which can improve convergence and overall model performance. This scaling is particularly important in deep networks like transformers, where maintaining stable gradients is crucial for effective learning.
        return self.embedding(x) * math.sqrt(self.d_model)


class LinearSoftmaxBlock(nn.Module):
    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.linear = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # Softmax using the last dimension
        # [batch, seq_len, d_model] --> [batch, seq_len]
        return torch.log_softmax(self.linear(x), dim=-1)

class Transformer(nn.Module):
    def __init__(self,
                 d_model : int,
                 seq_len : int,
                 vocab_size : int,
                 shared_vocab : bool,
                 no_of_enc_blocks : int,
                 no_of_dec_blocks : int,
                 head : int,
                 d_ff : int,
                 dropout : float,
                 ** _):
        super().__init__()

        self.pos_block = PositionalEncodingBlock(d_model, seq_len, dropout)

        self.input_embed_block = IOEmbeddingBlock(vocab_size, d_model)
        self.output_embed_block = self.input_embed_block if shared_vocab else IOEmbeddingBlock(vocab_size, d_model)
        self.output_projection = nn.Linear(d_model, vocab_size, bias= False)

        self.encoder_seq_block = EncoderSequenceBlock(no_of_enc_blocks, 
                                                      d_model,
                                                      head,
                                                      d_ff,
                                                      dropout)
        self.decoder_seq_block = DecoderSequenceBlock(no_of_dec_blocks,
                                                      d_model,
                                                      head,
                                                      d_ff,
                                                      dropout)

    def encode(self, src, src_mask):
        src = self.input_embed_block(src)
        src = self.pos_block(src)
        return self.encoder_seq_block(src, src_mask)

    def decode(self, encoder_output, src_mask, tgt, tgt_mask):
        tgt = self.output_embed_block(tgt)
        tgt = self.pos_block(tgt)
        return self.decoder_seq_block(tgt, encoder_output, src_mask, tgt_mask)



    def forward(self, src, tgt, src_mask, tgt_mask, **_):
        enc_output = self.encode(src, src_mask)
        dec_output =self.decode(enc_output, src_mask, tgt, tgt_mask)
        dec_output = self.output_projection.forward(dec_output)
        return dec_output # Returning raw logits, instead of softmax (unlike the original paper). 
                          # Becuase the loss criterion is CrossEntropyLoss (during training), it will automatically apply softmax (and log) to the output

