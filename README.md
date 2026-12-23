# mini-bpe

A byte-level BPE tokenizer written from scratch, because you understand tokenisation after you have written one.

![mini-bpe](docs/screenshot.jpg)

## Run it
```
python -m minibpe train data/sample.txt --vocab 400 --out tok.json
python -m minibpe encode "the river floods"
python -m minibpe decode 116 257 375
python -m minibpe stats data/sample.txt
python -m minibpe viz "any text here" --out viz.html
pip install pytest && python -m pytest
```

Text is split into word-like chunks before training, so merges never cross a word boundary (similar to GPT-2 style pre-splitting, with a simpler pattern). Ties are broken by the smallest pair, so training is deterministic. The sample is only about 5 KB, so large vocab sizes run out of useful pairs. Tests cover round trips, determinism, compression and a speed check (2000 merges on about 50 KB of shuffled sample words); it is not compared against any other tokenizer.
