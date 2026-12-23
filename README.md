# From Shakespeare to Iqbal
### Building a character-level GPT from scratch for Urdu poetry

> تری نگاہ میں ہے زندگی کا افسون
>
> *In your gaze lies the enchantment of life.*

I found this line twice while reading my model’s output. The first time I had lowered the sampling temperature to 0.7. The second time I had also applied top-p sampling. Both runs started with a newline and the same random seed. They agreed for two lines. Then one model output went straight into **خاک و خاک و خاک و خاک**.

That contrast is what interested me. How could a model produce a line I enjoyed reading and then repeat the same word four times? The line above comes from a [generated sample](results/decoding/temp_0.7_topk_None_topp_0.9_generated_text.txt). I searched the cleaned corpus for that exact line and didn’t find it. I then checked the rest of the samples.

[Follow the notebook](notebooks/journey.ipynb) · [Read the final code](gpt.py) · [Browse the Urdu samples](results/decoding) · [Run it locally](#run-it-locally)

## How I got here

I’m a PhD student in economics. In my NLP course I studied bigrams, embeddings, attention and transformers. For my course project I fine-tuned DistilBERT to classify social media posts. I knew how to use a pretrained transformer, but I wanted to see how those individual concepts fit together inside one.

I followed [Andrej Karpathy’s GPT lecture](https://www.youtube.com/watch?v=kCc8FmEb1nY) using Tiny Shakespeare. I was more comfortable writing separate functions than defining my own classes. That turned out to be useful: I could trace a character from the lookup table through each attention head to the next prediction.

Once that worked, I had a question of my own. If I replaced Shakespeare with Allama Iqbal’s Urdu poetry and trained a fresh model, how much of his poetry could it pick up from the characters alone?

## What changed between the bigram and GPT?

**Steps 1–7: one character of context.** Suppose the input is `the`. I want three predictions: after `t`, predict `h`; after `h`, predict `e`; after `e`, predict whatever comes next. I started with a table. Each row belonged to one character, and each column scored a possible next character. Cross-entropy rewarded the model for assigning more probability to the observed continuation. The problem was that the final `e` in *the* and *she* always selected the same row.

**Steps 8–15: learning where to look.** I first averaged the vectors for all characters up to the current position. I could reproduce that average with a triangular matrix. That was the point where attention made sense to me: keep the triangle, but let the model learn how much weight to give each visible position.

```python
scores = query(x) @ key(x).transpose(-2, -1) / head_size**0.5
scores = scores.masked_fill(tril[:T, :T] == 0, float("-inf"))
weights = F.softmax(scores, dim=-1)
```

The mask prevents the model from seeing the answer. Each head uses its own weights to combine the value vectors. Position embeddings distinguish where a character appears; multiple heads allow different weight patterns at the same position.

**Steps 16–19D: putting it together.** Attention moves information between positions. The feedforward network transforms each position separately. I added residual connections so each block could adjust the existing representation, normalized the inputs to both operations and used dropout during training. The final linear layer produces one score per character. During generation, I sample one character, append it and repeat.

I also learned how easy it is to get a convincing but misleading validation loss. An early batch function selected the validation split for drawing indices but still sliced training text. I excluded those early comparisons. The final code takes both inputs and targets from the selected split.

## Changing languages

The [Shakespeare run](results/samples/shakespeare.txt) had 65 characters in its vocabulary. It picked up the layout of a play, including speaker names, long before I could follow a conversation:

> COMINIUS:  
> So, my lord; I pray you, and leadly mother.

For [Iqbal’s poetry](https://huggingface.co/datasets/muneebable/Allama_Iqbal_Poetry-Kulliyat_e_qbal), even deciding what counted as a character required work. My initial extraction mixed the index with the poems. I changed the extraction so the text began with **ہمالہ**. I kept line breaks and the poetic signature mark ؔ, removed editorial footnotes and expanded the single symbol ﷲ into اللہ. My working text contained 333,424 characters across 10,404 lines, with 58 distinct Unicode code points.

I rebuilt the vocabulary and initialized the weights from scratch. For Shakespeare I split the text at 90%; for Urdu I moved that boundary to the next newline. That left 300,098 characters for training and 33,326 for validation. A poem could still span the split. Neither experiment had a separate test set.

## Did a larger model help?

I trained locally on an M4 MacBook Air with 24 GB of unified memory. The table reports the lowest **sampled validation cross-entropy** in each [training log](results/logs), in natural-log units per character. Lower is better. The context is the maximum number of characters visible to the model.

| Iqbal run | Parameters | Batch × context | Updates | Best update | Validation loss |
|---|---:|---:|---:|---:|---:|
| v1 | 814,906 | 32 × 64 | 5,000 | 5,000 | 1.9152 |
| v1.1 | 814,906 | 32 × 64 | 15,000 | 13,750 | 1.7931 |
| v2 | 823,098 | 16 × 128 | 15,000 | 14,750 | 1.7941 |
| v2.1 | 823,098 | 16 × 128 | 30,000 | 28,750 | **1.7507** |
| v3 | 10,783,546 | 32 × 256 | 7,500 | 2,750 | 1.7681 |

![Validation loss by cumulative training characters for five Iqbal runs](figures/exposure.png)

I initially compared runs by training steps. Then I realized one v3 update processed four times as many characters as a v2.1 update. Both runs processed **61.44 million character positions** in total, including repeated visits to the same text. The shorter runs closely overlap the longer ones early on.

The smaller v2.1 model had the lowest recorded loss. The gap was just 0.0174. I changed batch size, context, width and depth together, used one seed and evaluated at different numbers of checkpoints. I can’t isolate the effect of model size from that comparison.

![Training and validation curves with separate axes for Shakespeare and Iqbal](figures/checkpoints.png)

The clearest result came from v3 alone. At step 2,750 its training loss was 1.366 and validation loss was 1.768. By step 7,500 training loss had fallen to 0.325 while validation loss had risen to 2.596. The model kept improving on familiar text and getting worse on unseen text. I used the **2,750-step checkpoint** for decoding. Shakespeare’s best recorded checkpoint was step 3,500 (1.4743). The two panels use different scales; the corpora and character distributions differ.

## What if I keep the weights fixed?

For each of [19 decoding settings](results/decoding), I started with a newline, reset the seed to 1337 and generated 1,000 characters. Temperature changes how strongly I favor likely characters. Top-k restricts the choice to a fixed shortlist. Top-p lets the shortlist grow until it covers a chosen share of probability. I applied temperature before filtering.

![Repeated adjacent word pairs across 15 individual sampling settings](figures/repetition.png)

I split each output on whitespace, keeping punctuation attached, and counted neighboring word pairs. The percentage above is 100 × (1 − unique pairs / all pairs). With greedy decoding, **87.3%** of pairs repeated an earlier pair. The model got stuck here:

> میں اس کا مقام تھا میں اس کا مقام تھا  
> میں اس کا مقام تھا میں اس کا مقام تھا

But I wouldn’t choose a sampler by minimizing repetition. Some repetition is deliberate in poetry, and invented words can make a sample look diverse.

| Combined settings | Repeated pairs | Sample |
|---|---:|---|
| Temperature 0.7, top-p 0.9 | 9.7% | [Read](results/decoding/temp_0.7_topk_None_topp_0.9_generated_text.txt) |
| Temperature 0.8, top-p 0.9 | 13.0% | [Read](results/decoding/temp_0.8_topk_None_topp_0.9_generated_text.txt) |
| Temperature 0.9, top-p 0.9 | 3.4% | [Read](results/decoding/temp_0.9_topk_None_topp_0.9_generated_text.txt) |
| Temperature 0.8, top-k 5 | 13.4% | [Read](results/decoding/temp_0.8_topk_5_topp_None_generated_text.txt) |

I preferred the first sample. It had the opening line I liked, but also phrases such as **تمام تمام**. In the third sample, **اگر گھڑی آتا ہے** illustrates a different problem: the feminine noun گھڑی and the masculine verb form آتا do not agree in that reading. Recognizable words alone don’t make a sentence work.

## Can it write Urdu poetry?

I could recognize Iqbal’s vocabulary in words like خودی and فرنگ, and sometimes I liked an individual line. I struggled to follow a thought across successive lines. I didn’t evaluate meter systematically or ask other readers to score the poems. One sample per setting is enough to illustrate a failure, not to rank decoding strategies reliably.

### Did it copy lines from Iqbal?

I compared the 19 decoding samples and four saved Urdu outputs with both parts of the cleaned corpus. I counted each nonempty, newline-terminated line once per occurrence, trimmed spaces at the ends and left spelling and punctuation intact. I skipped the unfinished last line of each sample.

Of 699 generated lines, only three matched a complete training line: the separator **٭** twice and the single word **سلطنت** once. None matched a complete validation line. I also searched for each of the 675 lines with at least four whitespace-separated words anywhere in the cleaned text, including inside longer lines. None appeared verbatim. This check can miss shorter borrowed phrases and lines with small changes in spelling or punctuation.

If I repeat this project, I would first hold out complete poems and check for near matches as well. Then I would compare character and subword models with several seeds and ask Urdu readers to judge grammar, meaning and meter separately.

## Run it locally

Install Python 3.11+ and run the commands from the repository root. The default device is Apple MPS. Append `--device cpu` or `--device cuda` to the script commands for another device. The notebook retains the original MPS exercises.

```bash
python -m pip install -r requirements.txt
python figures.py
```

The plots use the included logs, saved notebook output and text samples. They require neither training data nor weights.

For training, download [Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/ng-video-lecture/master/input.txt) as input.txt. For Urdu, supply the ordered UTF-8 iqbal.txt starting at ہمالہ, one line of verse per line. The script performs the final cleanup, not the upstream extraction from [Hugging Face](https://huggingface.co/datasets/muneebable/Allama_Iqbal_Poetry-Kulliyat_e_qbal). The input file and upstream extraction script are not bundled. To check whether you have the same input, run `shasum -a 256 iqbal.txt` on macOS. My file before the final cleanup had this SHA-256 digest:

```text
e47603396a042fbe27c34ff2cbc14a6eee1f5ca6889677f2de86b22f80691b97
```

```bash
python gpt.py train shakespeare input.txt
python gpt.py train v3 iqbal.txt
python gpt.py sample v3 runs/v3_best.pth --temperature 0.7 --top-p 0.9
```

Training writes the best state dictionary and its sorted character vocabulary to runs/. Keep the .pth and .vocab files together. A new run with the same version reuses those paths. Older checkpoints need a matching .vocab file containing the exact sorted characters, including the initial newline, with no added separators. No trained weights are included.

The shared script uses AdamW at 0.0003, dropout 0.2 and training seed 1337. It averages 200 batches per split every 500 updates for Shakespeare or 250 for Urdu. The historical samples use a strict top-p cutoff; the cleaned sampler keeps the first character that reaches or exceeds the threshold. Numerical results can vary across devices.

## Credits

I followed [Karpathy’s lecture](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [companion code](https://github.com/karpathy/ng-video-lecture). The Urdu experiments use [muneebable’s Iqbal collection](https://huggingface.co/datasets/muneebable/Allama_Iqbal_Poetry-Kulliyat_e_qbal). For background: [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751).

