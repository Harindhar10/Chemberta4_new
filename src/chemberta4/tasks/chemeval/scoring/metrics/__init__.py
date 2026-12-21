"""One module per evaluator folder of the official ChemEval repo.

Each module exposes a function that takes the golds and the extracted answers
of one task file and returns ``(metrics, per_item[, notes])``: ``metrics`` maps
a metric name to a fraction in [0, 1] (the paper prints most of them x100),
``per_item`` holds each row's values, and ``notes`` records anything that
deviated from a plain run. ``chemberta4.tasks.chemeval.scoring.route`` picks
the module for a file.
"""
