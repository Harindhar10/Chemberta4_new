"""ChemEval's copied parsers, metrics and task tables.

The modules here are the official ChemEval evaluation scripts, ported so a run
scores answers exactly as the reference does. See CHEMEVAL.md for what was
copied and what was changed.

- ``names_text`` / ``names_image``: file name -> task code, metrics, level.
- ``parser_text`` / ``parser_image``: the rule-based answer extractors.
- ``metrics/``: one module per evaluator folder of the reference repo.
- ``route``: sends the rows of one task file to the right evaluator.
- ``aggregate``: per-file records and the level/dimension roll-up.
"""
