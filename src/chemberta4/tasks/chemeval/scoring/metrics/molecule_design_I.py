"""
Original files:
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/molecule_design_I.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Multimodel/3_code_evaluate/molecule_design_I.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Multimodel/3_code_evaluate/3design_I_补丁.py

SMILES -> IUPAC name. Per row (mean over the file):
  Exact Match   : lower-cased string equality
  BLEU          : nltk sentence_bleu, 4-gram uniform weights, word_tokenize, no smoothing
  Edit Distance : Levenshtein distance (len(gold) when there is no prediction)
  Tanimoto      : predicted name -> SMILES with OPSIN, compared with the SMILES given in the
                  query. Needs `py2opsin` and Java; otherwise reported as None.
"""
import re
import os
import shutil


from chemberta4.tasks.chemeval.scoring.metrics.molecule_design_S import tanimoto_list

_NLTK_READY = False
#to avoid java warnings when run on google collab enviorment
os.environ["JAVA_TOOL_OPTIONS"] = "-Xlog:disable -Xlog:all=off"

base_path = os.path.dirname(os.path.abspath(__file__))

jar_path = os.path.join(base_path, "opsin-cli-2.8.0-jar-with-dependencies.jar")
if not os.path.exists(jar_path):
    jar_path = "default"          # fall back to the jar bundled with py2opsin



def _nltk():
    global _NLTK_READY
    import nltk
    if not _NLTK_READY:
        for res in ("tokenizers/punkt", "tokenizers/punkt_tab"):
            try:
                nltk.data.find(res)
            except LookupError:
                nltk.download(res.split("/")[1], quiet=True)
        _NLTK_READY = True
    from nltk.tokenize import word_tokenize
    from nltk.translate.bleu_score import sentence_bleu
    return word_tokenize, sentence_bleu


def re_formers_DFM(string):
    match = re.search(r'"answer":\s*"([A-Za-z0-9]+)"', string)
    return match.group(1) if match else string


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def iupac_to_smiles(names):
    """OPSIN name -> SMILES (None when OPSIN cannot parse the name). Returns None for the whole
    list when OPSIN itself is unavailable (no py2opsin or no Java), so we never report a fake 0."""
    if shutil.which("java") is None:
        return None
    try:
        from py2opsin import py2opsin
    except ImportError:
        return None
    out = []
    for name in names:
        if not name:
            out.append(None)
            continue
        try:
            smi = py2opsin(chemical_name=name.replace(";", " "), output_format="SMILES", jar_fpath=jar_path)
        except Exception:
            smi = None
        out.append(smi or None)
    return out


GOLD_SMILES_PATTERNS = (
    r"given by SMILES: \n(.*)\nYou must output",                 # text split (read_file_iupac)
    r"corresponding SMILES:\s*(.+?)\s*Please provide",          # multimodal (3design_I_补丁.py)
)


def gold_smiles_from_query(query):
    for pattern in GOLD_SMILES_PATTERNS:
        match = re.search(pattern, query or "")
        if match:
            return match.group(1).strip()
    return ""


def design_I(golds, preds, queries):
    word_tokenize, sentence_bleu = _nltk()
    notes = []
    pres = []
    for pre in preds:
        if pre is not None and not isinstance(pre, str):
            pre = str(pre)
        pres.append(re_formers_DFM(pre) if pre else "")
    golds = [str(g) for g in golds]
    gold_smis = [gold_smiles_from_query(q) for q in queries]

    exact, bleus, edits = [], [], []
    for ref, pred in zip(golds, pres):
        if not pred:
            exact.append(0)
            bleus.append(0)
            edits.append(len(ref))
            continue
        exact.append(int(ref.lower() == pred.lower()))
        bleus.append(sentence_bleu([word_tokenize(ref.lower())], word_tokenize(pred.lower()),
                                   weights=(0.25, 0.25, 0.25, 0.25)))
        edits.append(levenshtein(ref, pred))

    pred_smis = iupac_to_smiles(pres)
    if pred_smis is None:
        sims = [None] * len(pres)
        notes.append("Tanimoto skipped: py2opsin / Java (OPSIN) not available")
    else:
        sims = tanimoto_list(pred_smis, gold_smis)

    n = len(pres)
    metrics = {
        "Exact Match": sum(exact) / n if n else 0.0,
        "BLEU": sum(bleus) / n if n else 0.0,
        "Tanimoto": (sum(sims) / n if n else 0.0) if pred_smis is not None else None,
        "Edit Distance": sum(edits) / n if n else 0.0,
    }
    per_item = [{"Exact Match": e, "BLEU": b, "Tanimoto": s, "Edit Distance": d}
                for e, b, s, d in zip(exact, bleus, sims, edits)]
    return metrics, per_item, notes
