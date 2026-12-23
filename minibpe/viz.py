import html

# six soft earthy highlighter colours, cycled by token position
COLOURS = ["#e8c9a0", "#c9d5a8", "#e3b8a8", "#b9d0c8", "#ddd0a0", "#d4bfd0"]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>minibpe viz</title>
<style>
  body {{ margin: 0; background: #f6f0e1; color: #2b2620; font: 16px/1.5 system-ui, sans-serif; }}
  main {{ max-width: 860px; margin: 0 auto; padding: 40px 20px 60px; }}
  h1 {{ font: 700 26px Georgia, serif; margin: 0 0 4px; }}
  .sub {{ color: #6b6254; margin: 0 0 24px; }}
  .stats {{ display: flex; flex-wrap: wrap; gap: 28px; margin: 0 0 24px; padding: 0 0 16px; border-bottom: 1px solid #d8cdb4; }}
  .stats div span {{ display: block; font: 700 24px Georgia, serif; }}
  .stats div small {{ color: #6b6254; }}
  .tokens {{ font: 18px/2.1 ui-monospace, Menlo, Consolas, monospace; white-space: pre-wrap; word-break: break-word; background: #fbf7ec; padding: 18px; border: 1px solid #d8cdb4; }}
  .t {{ border-radius: 3px; padding: 2px 0; cursor: default; }}
  .t:hover {{ outline: 2px solid #2b2620; }}
  #tip {{ position: fixed; pointer-events: none; background: #2b2620; color: #f6f0e1; font: 13px ui-monospace, monospace; padding: 4px 8px; display: none; }}
  p.note {{ color: #6b6254; font-size: 14px; margin-top: 18px; }}
</style>
</head>
<body>
<main>
  <h1>Tokens</h1>
  <p class="sub">Each coloured block is one token. Hover a block to see its id.</p>
  <div class="stats">
    <div><span>{n_tokens}</span><small>tokens</small></div>
    <div><span>{n_bytes}</span><small>bytes</small></div>
    <div><span>{ratio:.2f}</span><small>bytes per token</small></div>
    <div><span>{vocab}</span><small>vocab size</small></div>
  </div>
  <div class="tokens" id="out">{body}</div>
  <p class="note">Blocks that show a replacement character are pieces of a multi-byte character split across tokens.</p>
</main>
<div id="tip"></div>
<script>
  var tip = document.getElementById("tip");
  document.getElementById("out").addEventListener("mousemove", function (e) {{
    var t = e.target.closest(".t");
    if (!t) {{ tip.style.display = "none"; return; }}
    tip.textContent = "id " + t.dataset.id + (t.dataset.bytes ? "  bytes " + t.dataset.bytes : "");
    tip.style.display = "block";
    tip.style.left = (e.clientX + 12) + "px";
    tip.style.top = (e.clientY + 16) + "px";
  }});
  document.getElementById("out").addEventListener("mouseleave", function () {{ tip.style.display = "none"; }});
</script>
</body>
</html>
"""


def write_html(tok, text, path):
    ids = tok.encode(text)
    parts = []
    for i, tid in enumerate(ids):
        raw = tok.vocab[tid]
        shown = html.escape(raw.decode("utf-8", errors="replace"))
        hexbytes = " ".join(f"{b:02x}" for b in raw)
        parts.append(
            f'<span class="t" style="background:{COLOURS[i % len(COLOURS)]}" '
            f'data-id="{tid}" data-bytes="{hexbytes}">{shown}</span>'
        )
    n_bytes = len(text.encode("utf-8"))
    page = PAGE.format(
        body="".join(parts), n_tokens=len(ids), n_bytes=n_bytes,
        ratio=n_bytes / max(len(ids), 1), vocab=tok.vocab_size,
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
