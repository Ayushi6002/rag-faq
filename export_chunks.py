import json
import sys
from itertools import groupby
from pathlib import Path

src = Path(sys.argv[1] if len(sys.argv) > 1 else "data/chunks/chunks.jsonl")
chunks = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
chunks.sort(key=lambda c: c["source_file"])  # stable: keeps document order within a file

out = ["# Chunks", "", f"Total: {len(chunks)}", ""]
for name, group in groupby(chunks, key=lambda c: c["source_file"]):
    items = list(group)
    out += [f"## {name} ({len(items)} chunks)", ""]
    for n, c in enumerate(items, 1):
        page = f" | page {c['page']}" if c.get("page") else ""
        out += [
            f"### {n}. {c['section']}{page}",
            f"`{c['chunk_id']}` | {c['token_count']} tokens",
            "",
            "~~~text",
            c["text"],
            "~~~",
            "",
        ]

Path("chunks_review.md").write_text("\n".join(out), encoding="utf-8")
print(f"Wrote chunks_review.md with {len(chunks)} chunks")
