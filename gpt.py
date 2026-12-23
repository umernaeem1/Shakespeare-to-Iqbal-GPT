"""Step 19D: train or sample a character GPT. Run python gpt.py -h."""
import argparse
from pathlib import Path
import re

import torch
import torch.nn as nn
from torch.nn import functional as F

# batch size, context length, embedding width, heads, blocks, updates
settings = {
    "shakespeare": (64, 256, 384, 6, 6, 5000),
    "v1": (32, 64, 128, 4, 4, 5000),
    "v1.1": (32, 64, 128, 4, 4, 15000),
    "v2": (16, 128, 128, 4, 4, 15000),
    "v2.1": (16, 128, 128, 4, 4, 30000),
    "v3": (32, 256, 384, 6, 6, 7500),
}


def prepare_urdu(clean_text):
    lines = clean_text.splitlines()

    lines = [
        line for line in lines
        if not line.strip().startswith(("؎", "۱؎"))
    ]

    clean_text = "\n".join(lines)

    remove_chars = ["*", "۱", "؎", "\u0656", "\u0657"]

    for char in remove_chars:
        clean_text = clean_text.replace(char, "")

    replacements = {
        "\u200c": " ",
        "ﷲ": "اللہ",
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"'
    }

    for src, dst in replacements.items():
        clean_text = clean_text.replace(src, dst)

    clean_text = re.sub(r"[ \t]+", " ", clean_text)
    return clean_text


def build_model(vocab_size, config, device):
    _, block_size, num_embed, num_heads, num_blocks, _ = config
    head_size = num_embed // num_heads
    dropout = 0.2

    # Keep the original checkpoint names, including "positional_embeb".
    token_embed = nn.Embedding(vocab_size, num_embed).to(device)
    position_embed = nn.Embedding(block_size, num_embed).to(device)
    lm_head = nn.Linear(num_embed, vocab_size).to(device)

    tril = torch.tril(torch.ones(block_size, block_size, device=device))

    queries = nn.ModuleList(
        nn.ModuleList(
            [nn.Linear(num_embed, head_size, bias=False) for _ in range(num_heads)]
        )
        for _ in range(num_blocks)
    ).to(device)

    keys = nn.ModuleList(
        nn.ModuleList(
            [nn.Linear(num_embed, head_size, bias=False) for _ in range(num_heads)]
        )
        for _ in range(num_blocks)
    ).to(device)

    values = nn.ModuleList(
        nn.ModuleList(
            [nn.Linear(num_embed, head_size, bias=False) for _ in range(num_heads)]
        )
        for _ in range(num_blocks)
    ).to(device)

    ln1 = nn.ModuleList(
        nn.LayerNorm(num_embed)
        for _ in range(num_blocks)
    ).to(device)

    ln2 = nn.ModuleList(
        nn.LayerNorm(num_embed)
        for _ in range(num_blocks)
    ).to(device)

    ln_f = nn.LayerNorm(num_embed).to(device)

    projections = nn.ModuleList([
        nn.Linear(num_embed, num_embed)
        for _ in range(num_blocks)
    ]).to(device)

    feedforward = nn.ModuleList(
        nn.Sequential(
            nn.Linear(num_embed, 4 * num_embed),
            nn.ReLU(),
            nn.Linear(4 * num_embed, num_embed)
        )
        for _ in range(num_blocks)
    ).to(device)

    model_components = nn.ModuleDict({
        "token_embed": token_embed,
        "positional_embeb": position_embed,
        "queries": queries,
        "key_layers": keys,
        "value_layers": values,
        "projections": projections,
        "feedforward": feedforward,
        "ln1": ln1,
        "ln2": ln2,
        "ln_f": ln_f,
        "lm_head": lm_head
    })

    def self_attention(x, query, key, value, training):
        T = x.shape[1]
        scores = query(x) @ key(x).transpose(-2, -1) / head_size**0.5
        scores = scores.masked_fill(tril[:T, :T] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return F.dropout(weights, p=dropout, training=training) @ value(x)

    def multi_head_attention(x, block, training):
        heads = []
        for i in range(num_heads):
            heads.append(self_attention(
                x, queries[block][i], keys[block][i], values[block][i], training
            ))
        attention = projections[block](torch.cat(heads, dim=-1))
        return F.dropout(attention, p=dropout, training=training)

    def forward(idx, target=None, training=False):
        positions = torch.arange(idx.shape[1], device=device)
        x = token_embed(idx) + position_embed(positions)
        for block in range(num_blocks):
            x = x + multi_head_attention(ln1[block](x), block, training)
            ff = feedforward[block](ln2[block](x))
            x = x + F.dropout(ff, p=dropout, training=training)
        logits = lm_head(ln_f(x))
        loss = None
        if target is not None:
            loss = F.cross_entropy(logits.flatten(0, 1), target.flatten())
        return logits, loss

    return model_components, forward

def train(model, forward, text, stoi, version, device, path):
    batch_size, block_size, _, _, _, steps = settings[version]
    interval = 500 if version == "shakespeare" else 250
    split = int(0.9 * len(text))
    if version != "shakespeare":
        split = text.index("\n", split) + 1
    data = torch.tensor([stoi[ch] for ch in text])
    train_data, val_data = data[:split], data[split:]

    def get_batch(source):
        starts = torch.randint(len(source) - block_size, (batch_size,))
        idx = starts[:, None] + torch.arange(block_size)
        return source[idx].to(device), source[idx + 1].to(device)

    @torch.no_grad()
    def estimate_loss(source):
        losses = []
        for _ in range(200):
            _, loss = forward(*get_batch(source))
            losses.append(loss.item())
        return sum(losses) / len(losses)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    best = float("inf")
    for step in range(1, steps + 1):
        _, loss = forward(*get_batch(train_data), training=True)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % interval == 0:
            train_loss = estimate_loss(train_data)
            val_loss = estimate_loss(val_data)
            print(f"{step}: train {train_loss:.5f} | val {val_loss:.5f}")
            if val_loss < best:
                best = val_loss
                torch.save(model.state_dict(), path)


@torch.no_grad()
def generate(forward, idx, block_size, count, temperature, top_k, top_p):
    for _ in range(count):
        logits, _ = forward(idx[:, -block_size:])
        scores = logits[:, -1, :] / temperature
        if top_k is not None:
            cutoff = scores.topk(top_k).values[:, -1:]
            scores = scores.masked_fill(scores < cutoff, float("-inf"))
        if top_p is not None:
            ordered, indices = scores.sort(descending=True)
            cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
            # Retain the character that first reaches the threshold.
            remove = cumulative >= top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            mask = torch.zeros_like(remove).scatter(1, indices, remove)
            scores = scores.masked_fill(mask, float("-inf"))
        next_token = torch.multinomial(scores.softmax(dim=-1), 1)
        idx = torch.cat((idx, next_token), dim=1)
    return idx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train", "sample"])
    parser.add_argument("version", choices=settings)
    parser.add_argument("source", type=Path, help="Training text or saved .pth for sampling")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1337, help="Sampling seed")
    args = parser.parse_args()
    config = settings[args.version]
    device = torch.device(args.device)
    if args.action == "train":
        text = args.source.read_text(encoding="utf-8")
        if args.version != "shakespeare":
            text = prepare_urdu(text)
        chars = "".join(sorted(set(text)))
        path = Path("runs") / f"{args.version}_best.pth"
        path.parent.mkdir(exist_ok=True)
        path.with_suffix(".vocab").write_text(chars, encoding="utf-8")
    else:
        path = args.source
        chars = path.with_suffix(".vocab").read_text(encoding="utf-8")

    stoi = {ch: i for i, ch in enumerate(chars)}
    torch.manual_seed(1337)
    model, forward = build_model(len(chars), config, device)
    if args.action == "train":
        train(model, forward, text, stoi, args.version, device, path)

    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    torch.manual_seed(args.seed)
    start = torch.tensor([[stoi["\n"]]], device=device)
    tokens = generate(forward, start, config[1], args.count,
                      args.temperature, args.top_k, args.top_p)
    print("".join(chars[i] for i in tokens[0].tolist()))


if __name__ == "__main__":
    main()
