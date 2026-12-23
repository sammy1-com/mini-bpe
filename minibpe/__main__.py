import argparse
import sys

from .tokenizer import Tokenizer, train
from .viz import write_html


def main(argv=None):
    p = argparse.ArgumentParser(prog="minibpe", description="A small byte-level BPE tokenizer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train", help="learn merges from a text file")
    t.add_argument("file")
    t.add_argument("--vocab", type=int, default=400, help="total vocab size, at least 256")
    t.add_argument("--out", default="tok.json")

    for name, help_ in [("encode", "text to ids"), ("decode", "ids to text"),
                        ("stats", "compression ratio on a file"), ("viz", "write an HTML page")]:
        s = sub.add_parser(name, help=help_)
        s.add_argument("--tok", default="tok.json", help="tokenizer file (default tok.json)")
        if name == "encode":
            s.add_argument("text")
        elif name == "decode":
            s.add_argument("ids", type=int, nargs="+")
        elif name == "stats":
            s.add_argument("file")
        else:
            s.add_argument("text")
            s.add_argument("--out", default="viz.html")

    args = p.parse_args(argv)

    if args.cmd == "train":
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
        tok = train(text, args.vocab)
        tok.save(args.out)
        print(f"learned {len(tok.merges)} merges, vocab size {tok.vocab_size}, saved to {args.out}")
        return 0

    try:
        tok = Tokenizer.load(args.tok)
    except FileNotFoundError:
        print(f"no tokenizer at {args.tok}, run 'train' first", file=sys.stderr)
        return 1

    if args.cmd == "encode":
        print(" ".join(map(str, tok.encode(args.text))))
    elif args.cmd == "decode":
        print(tok.decode(args.ids))
    elif args.cmd == "stats":
        with open(args.file, encoding="utf-8") as f:
            text = f.read()
        n_bytes = len(text.encode("utf-8"))
        n_tokens = len(tok.encode(text))
        print(f"bytes:  {n_bytes}")
        print(f"tokens: {n_tokens}")
        print(f"ratio:  {n_bytes / max(n_tokens, 1):.2f} bytes per token")
    else:
        write_html(tok, args.text, args.out)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
