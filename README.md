# Transformer from Scratch

> An implementation of the Transformer architecture from *Attention Is All You Need*
> (Vaswani et al., 2017), built from the paper's equations. Includes encoder-decoder,
> GPT (decoder-only), and BERT (encoder-only) variants, trained on Shakespeare, with a
> controlled character-level vs. BPE tokenization experiment.

## Overview

The goal of this implementation was to develop a deeper understanding of transformers — not from a tutorial, but by reading the original paper and translating its equations directly into code. Beyond the core architecture, I implemented three architecture variants, trained a GPT-style model on the Tiny Shakespeare dataset, and ran a controlled experiment comparing character-level and BPE tokenization.

## What's included

- **Architecture** — the full transformer built from scratch: multi-head attention, positional encoding, feed-forward network, and encoder/decoder layers with residual connections and layer normalization.
- **Three variants** — encoder-decoder (original), GPT (decoder-only), and BERT (encoder-only).
- **Training** — a decoder-only GPT trained on the Tiny Shakespeare dataset.
- **Tokenizer experiment** — character-level vs. a from-scratch BPE tokenizer, compared fairly via bits-per-character.

## Architecture notes

The three variants differ primarily in their attention:

- **Original (translation)** — an encoder-decoder architecture that uses cross-attention to connect the two stacks.
- **GPT** — a decoder-only architecture using masked (causal) self-attention.
- **BERT** — an encoder-only architecture using unmasked (bidirectional) self-attention.

## Results

### Training

![Training curves — character-level vs BPE](results/training_curves.png)

Both models train stably, but the BPE model overfits noticeably harder — its validation loss diverges from the training loss much earlier than the character-level model's. This is the visible symptom behind the tokenizer finding below.

Dropout (as described in Section 5.4 of the paper) was added to both models to regularize training. An earlier run without dropout overfit badly, with validation loss diverging sharply from training loss; adding dropout brought the two back in line.

### Tokenizer experiment

I started with character-level tokenization as a simple baseline, then implemented BPE (byte-pair encoding) from scratch, since BPE is generally expected to improve model performance.

Because the two tokenizers predict over different vocabulary sizes, their raw cross-entropy losses aren't directly comparable. The fair metric is **bits-per-character**, which normalizes for vocabulary size (lower is better).

![Bits-per-character comparison](results/bpc_comparison.png)

| Tokenizer | Best bits/char | Compression |
|-----------|----------------|-------------|
| Character-level | 2.07 | 1.0× |
| BPE (500 merges) | 2.21 | 2.27× |

Surprisingly, character-level tokenization achieved **lower** bits-per-character and generalized better overall. The reason comes down to the size of the model and dataset: BPE's ~2.3× compression makes the tokenized dataset smaller, so the model makes more passes over the same data in a given number of steps — causing it to overfit faster. BPE's advantages (efficiency and subword structure) likely require larger datasets and vocabularies to materialize; they don't pay off at this scale.

### Generated samples

Both models produce Shakespeare-shaped text — recognizable structure and character names, but not coherent meaning — which is the expected ceiling for a small character-level model.

**Character-level model:**

```
ROMEO:
What does thou do continue is the continue?

VOLUMNIA:
Hay more!
Why do you say? he goes?

MERCUTIO:
And unswer I cannot be beloved?

TRANIO:
Peace! no first, here consul, your grace.

Second Citizen:
You shall be well-stongue can stoop and in proper.

BUCKINGHAM:
What, stay you must be means with me air
Before forth. What should rats and the shead off;
But well steelling hurts of that
I do pleas
```

**BPE model:**

```
ROMEO:--
Is not so; come little of herefor
Shall I had down goodly to say to be missome to after.
You have sunto the word the service:
'Tis the truth, you best my lord,
For I had rather glive: you, I will not bid you
So hath been you?

LEONTES:
A prrison, a great the best,
Than he shame water shall come to this man,
Of hunder that the corsembling and revets of
```

## Key things I learned

- **Reading a paper and translating equations to code** — mapping notation like the scaled dot-product attention formula directly into PyTorch, and understanding *why* each piece exists (for example, scaling by √dₖ to keep the softmax gradients stable).
- **Diagnosing and fixing overfitting** — recognizing overfitting from a validation curve diverging from the training curve, and fixing it by adding dropout as described in the paper.
- **Why the tokenizer result was surprising** — BPE is generally expected to outperform character-level tokenization, but at small scale its compression caused faster overfitting, so character-level won on bits-per-character. Understanding *why* required thinking about how compression interacts with dataset size and overfitting.
- **Shape and dimension debugging** — threading `d_model` correctly through every component, and getting the tensor reshapes right for multi-head attention (the `view` / `transpose` split into heads), was where most of the real debugging happened.

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Transformer_Final.ipynb
```

A GPU is recommended for training but not required. The notebook downloads the Tiny Shakespeare dataset automatically.

## References

- Vaswani et al., *Attention Is All You Need* (2017) — https://arxiv.org/abs/1706.03762

---

<!--
NOTE ON IMAGES:
GitHub image paths can't contain raw spaces. The references above encode the
spaces in your Obsidian filenames as %20, so they work as-is. For cleaner links,
consider renaming the files in results/ to something like:
  training_curves.png   and   bpc_comparison.png
and updating the two image lines accordingly.
-->
