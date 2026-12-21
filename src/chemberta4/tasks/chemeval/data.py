"""The ChemEval dataset, read straight from the Hugging Face Hub.

One split per modality of ``Ooo1/ChemEval``:

- ``text``: ``query``, ``target``, ``filename``
- ``multimodal``: ``query``, ``target``, ``file_path``, ``img_name``, ``image``

Nothing is copied into the repo. ``load_split`` calls ``load_dataset``, which
keeps its own cache under ``HF_HOME``, and the images stay in that cache: a
request carries a row number, and the worker asks the dataset for that row's
image when it is about to send it.

The ``filename`` / ``file_path`` column is what decides a row's task: it is the
name of the task file in the official repo, and the scoring code routes on it
(see ``scoring/names_text.py`` and ``scoring/names_image.py``). A row whose
file name is in neither table cannot be scored, so ``build_requests`` skips it
with a message rather than failing the run.
"""

from __future__ import annotations

from typing import Any, Callable, NamedTuple

from chemberta4.tasks.chemeval.scoring.names_image import resolve_image_task
from chemberta4.tasks.chemeval.scoring.names_text import TASK_CODE, resolve_n_shot

#: The dataset both modalities come from.
DS_URI = "Ooo1/ChemEval"

#: Modality -> the split of :data:`DS_URI` that holds it.
SPLITS = {"text": "text", "multimodal": "multimodal"}


class Request(NamedTuple):
    """One row to send to the model, in either modality.

    ``filename`` is the ``filename`` column for text rows and the ``file_path``
    column for multimodal ones; both name the same thing, the task file, so the
    rest of the pipeline only has to know one field.
    """

    modality: str
    row: int
    query: str
    gold: Any
    filename: str
    img_name: str | None
    shot: str
    task_code: str

    @property
    def custom_id(self) -> str:
        """A stable id for this row, also used by the batch APIs.

        >>> Request("text", 7, "q", "a", "BBBP_test.json", None, "0shot", "MolPC").custom_id
        'text-r7'
        """
        return f"{self.modality}-r{self.row}"


def load_split(modality: str, limit: int | None = None):
    """The dataset rows of one modality, as a ``datasets.Dataset``.

    ``limit`` keeps the first N rows, for a smoke test.
    """
    from datasets import load_dataset

    if modality not in SPLITS:
        raise ValueError(f"modality must be one of {sorted(SPLITS)}, not {modality!r}")
    ds = load_dataset(DS_URI, split=SPLITS[modality])
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return ds


def image_getter(ds) -> Callable[[int], Any]:
    """A function that returns the image of one row, decoded on demand.

    Keeping this a lookup rather than a field on the request is what stops a
    multimodal run from holding every image in memory at once.
    """
    return lambda row: ds[row]["image"]


def build_requests(ds, modality: str) -> list[Request]:
    """Every request a run over ``ds`` will send.

    Text rows carry the shot setting their file (or, for the five
    Advanced-Knowledge files, their query) implies; multimodal rows are
    zero-shot throughout.
    """
    name_column = "filename" if modality == "text" else "file_path"
    requests: list[Request] = []
    skipped: dict[str, int] = {}
    for row, record in enumerate(ds):
        filename = record[name_column]
        try:
            if modality == "text":
                shot = f"{resolve_n_shot(filename, record.get('query'))}shot"
                task_code = TASK_CODE[filename]
            else:
                shot = "0shot"
                task_code = resolve_image_task(filename, record.get("img_name"))[0]
        except (KeyError, ValueError):
            skipped[filename] = skipped.get(filename, 0) + 1
            continue
        requests.append(
            Request(
                modality=modality,
                row=row,
                query=record.get("query", ""),
                gold=record["target"],
                filename=filename,
                img_name=record.get("img_name"),
                shot=shot,
                task_code=task_code,
            )
        )
    for filename, n in skipped.items():
        print(f"[skip] {n} row(s) of an unknown task file: {filename}")
    return requests
