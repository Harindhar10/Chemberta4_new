from collections import defaultdict
import os 
from dotenv import load_dotenv

load_dotenv()

token = os.getenv("HF_TOKEN")

PROVENANCE = {
    "smiles": (
        "[Codemaster67/Unichem_deduplication_deepchem]"
        "(https://huggingface.co/datasets/Codemaster67/Unichem_deduplication_deepchem)",
        "Bemis-Murcko scaffold split (DeepChem algorithm) of deduplicated UniChem. "
        "Train rows drawn from the `train` split, validation rows from `test`, so "
        "no scaffold is shared between them.",
    ),
    "instruction": (
        "[nvidia/Nemotron-Post-Training-Dataset-v2]"
        "(https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2)",
        "`stem` split. Stored as a JSON string of the original `messages` list "
        "so the chat template can be applied downstream.",
    ),
    "fineweb": (
        "[HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)",
        "General educational web text, for retaining general ability.",
    ),
    "chempile": (
        "[jablonkagroup/chempile-paper](https://huggingface.co/datasets/jablonkagroup/chempile-paper)",
        "arXiv chemistry and materials-science papers.",
    ),
}


def measure(ds, tokenizer):
    """rows and tokens per (split, source), measured on the stored text."""
    stats = {}
    for split in ds:
        per = defaultdict(lambda: {"rows": 0, "tokens": 0})
        texts = ds[split]["text"]
        sources = ds[split]["source"]
        # batched encode: one call per 1000 rows, not one per row
        for i in range(0, len(texts), 1000):
            chunk, srcs = texts[i:i + 1000], sources[i:i + 1000]
            lens = [len(x) for x in
                    tokenizer(chunk, add_special_tokens=False)["input_ids"]]
            for s, n in zip(srcs, lens):
                per[s]["rows"] += 1
                per[s]["tokens"] += n
        stats[split] = dict(per)
    return stats


def _table(per):
    total = sum(v["tokens"] for v in per.values()) or 1
    lines = ["| source | rows | tokens | share | tokens/row |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for s in sorted(per, key=lambda k: -per[k]["tokens"]):
        v = per[s]
        lines.append(f"| `{s}` | {v['rows']:,} | {v['tokens']:,} | "
                     f"{v['tokens']/total:.1%} | {v['tokens']/max(v['rows'],1):.0f} |")
    lines.append(f"| **total** | **{sum(v['rows'] for v in per.values()):,}** | "
                 f"**{total:,}** | **100%** | |")
    return "\n".join(lines)


def make_card(stats, repo, tokenizer_name, mix, total_tokens,
              valid_fraction, seed):
    tr = stats.get("train", {})
    va = stats.get("valid", {})
    n_tr = sum(v["tokens"] for v in tr.values())
    n_va = sum(v["tokens"] for v in va.values())

    src_rows = "\n".join(
        f"| `{s}` | {PROVENANCE[s][0]} | {PROVENANCE[s][1]} |"
        for s in mix if s in PROVENANCE
    )
    mix_rows = "\n".join(
        f"| `{s}` | {r:.0%} | {tr.get(s, {}).get('tokens', 0)/max(n_tr,1):.1%} |"
        for s, r in sorted(mix.items(), key=lambda x: -x[1])
    )

    return f"""# Chemistry pretraining mixture

A token-budgeted mixture of chemical structures, chemistry literature,
instruction data and general web text, for continued pretraining.

**{n_tr + n_va:,} tokens total** \u2014 {n_tr:,} train, {n_va:,} validation \u2014
measured with the `{tokenizer_name}` tokenizer.

> Token counts are tokenizer-specific. SMILES tokenize at roughly one token
> per character under a general-purpose BPE, so these numbers will differ
> substantially under another tokenizer.

## Composition

### train

{_table(tr)}

### valid

{_table(va)}

### Requested vs realised mix

| source | requested | realised (train tokens) |
| --- | ---: | ---: |
{mix_rows}

Budgets are filled a whole document at a time, so each source overshoots by
at most one document. Sources with long documents and small shares deviate
most.

## Schema

| column | type | description |
| --- | --- | --- |
| `text` | string | The training text. See the note below for `instruction` rows. |
| `source` | string | Which source the row came from: {', '.join(f'`{s}`' for s in mix)}. |

### Reading `instruction` rows

Rows with `source == "instruction"` hold a **JSON string** of the original
`messages` list, not plain text, so the chat template can be applied at
training time:

```python
import json

if row["source"] == "instruction":
    msgs = json.loads(row["text"])
    ids = tokenizer.apply_chat_template(
        msgs, tokenize=True, return_dict=False
    )
else:
    ids = tokenizer.encode(row["text"], add_special_tokens=False)
```

`return_dict=False` matters: in transformers 5.x `apply_chat_template`
returns a `BatchEncoding` dict by default, so `len()` gives the key count
rather than the token count.

Every other source stores plain text.

## Sources

| key | dataset | notes |
| --- | --- | --- |
{src_rows}

## Build parameters

| parameter | value |
| --- | --- |
| tokenizer | `{tokenizer_name}` |
| requested total | {total_tokens:,} tokens |
| mix | `{mix}` |
| valid fraction | {valid_fraction} (extra, on top of the train budget) |
| seed | {seed} |

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{repo}")
print(ds["train"][0]["source"], ds["train"][0]["text"][:200])
```

## Caveats

- **Validation is not held out by source.** Train and validation come from
  the same streams, adjacent in stream order. For `smiles` they come from
  different scaffold-split splits, so molecules there are genuinely
  disjoint; the other sources are not guaranteed to be.
- **Text is a decode round-trip.** Documents were tokenized to measure the
  budget, then decoded back to text. Byte-level BPE makes this lossless for
  valid UTF-8, but the stored text is not byte-identical to the upstream
  original by construction.
- **No deduplication across sources.** Each source was deduplicated
  upstream where applicable; overlap between sources was not checked.
- Licensing follows each upstream dataset. Check them before redistributing.
"""


def make_and_push_card(ds, tokenizer, repo, tokenizer_name, mix,
                       total_tokens, valid_fraction, seed):
    """Measure, build the card, and upload it, keeping the YAML header that
    push_to_hub generated (it carries the dataset_info the viewer uses)."""
    from huggingface_hub import HfApi, hf_hub_download

    stats = measure(ds, tokenizer)
    body = make_card(stats, repo, tokenizer_name, mix, total_tokens,
                     valid_fraction, seed)

    header = ""
    try:
        existing = open(hf_hub_download(repo, "README.md", repo_type="dataset")).read()
        if existing.startswith("---"):
            end = existing.index("\n---", 3) + 4
            header = existing[:end].rstrip() + "\n\n"
    except Exception:
        pass        # no README yet; the card still uploads fine without it

    HfApi().upload_file(
        path_or_fileobj=(header + body).encode(),
        path_in_repo="README.md",
        repo_id=repo,
        repo_type="dataset",
        commit_message="Add dataset card",
        token=token
    )
    print(f"card pushed to https://huggingface.co/datasets/{repo}")
    return stats