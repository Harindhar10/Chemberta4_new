"""ChemEval: one benchmark, two modalities, two entry points.

``python scripts/evaluate.py --task chemeval --modality text|multimodal`` runs
two stages over the same run directory:

- ``--stage generate`` sends every dataset row to the model and appends the
  answers to ``results.jsonl``;
- ``--stage evaluate`` reads that file back and writes the scores.

``--stage all`` (the default) does both. Both modalities use the same request
builder, the same record schema and the same file names, so the only thing the
modality decides is whether a row's image is sent with its query and which
routing table scores it.

See CHEMEVAL.md for the port's provenance and the deliberate differences from
the official scripts.
"""
