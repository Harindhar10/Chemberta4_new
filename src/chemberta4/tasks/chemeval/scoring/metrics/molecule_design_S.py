"""
Original files:
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/molecule_design_S.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Textual/code%20evaluate/smiles_canonicalization.py
  https://github.com/USTC-StarTeam/ChemEval/blob/main/Multimodel/3_code_evaluate/molecule_design_S.py

Used for SMILES outputs: IUPAC->SMILES, SMILES<->SELFIES, molecule generation from text,
(multimodal) 2D molecule recognition.

Per row: Tanimoto similarity of Morgan fingerprints (radius 2, 2048 bits) between the
canonicalised prediction and gold; an invalid / missing prediction scores 0.
  Tanimoto           = mean over ALL rows
  Valid Output Ratio = rows whose prediction is a valid molecule / all rows  (the "(xx%)")
"""
import selfies as sf
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# identical bits to AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048) used by the original
_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def canonicalize_molecule_smiles(smiles, return_none_for_error=True, sort_things=True,
                                 isomeric=True, kekulization=True, allow_empty_part=False):
    new_things = []
    for thing in smiles.split(";"):
        try:
            if thing == "" and not allow_empty_part:
                raise ValueError("SMILES contains empty part.")
            mol = Chem.MolFromSmiles(thing)
            if mol is None:
                raise ValueError("Could not parse SMILES: " + thing)
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            new_things.append(Chem.MolToSmiles(mol, kekuleSmiles=kekulization, isomericSmiles=isomeric))
        except Exception as e:
            if return_none_for_error:
                return None
            raise RuntimeError("Error in processing SMILES: " + str(e)) from e
    if sort_things:
        new_things = sorted(new_things)
    return ".".join(new_things)


def is_too_long_or_single_smis(smiles, min_length=4908):
    return len(smiles) >= min_length or len(set(smiles)) == 1


def fingerprint(smiles):
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    return None if mol is None else _MORGAN.GetFingerprint(mol)


def tanimoto_list(pred_smiles, gold_smiles):
    """calculate_tanimoto_similarity(): 0 when either side has no fingerprint."""
    sims = []
    for p, g in zip(pred_smiles, gold_smiles):
        fp_p, fp_g = fingerprint(p), fingerprint(g)
        sims.append(DataStructs.TanimotoSimilarity(fp_p, fp_g) if fp_p is not None and fp_g is not None else 0)
    return sims


def _canonical_pred(item, multimodal):
    """Prediction after calculate_smiles_metrics(); None = no answer / invalid."""
    if item is None or item == "":
        return None
    if not isinstance(item, str):          # e.g. a list of SMILES; the official code crashes here
        return None
    if not multimodal and is_too_long_or_single_smis(item):   # text version only
        return None
    return canonicalize_molecule_smiles(item)


def design_S(golds, preds, name="", multimodal=False):
    notes = []
    gold_list, pred_list = [], []
    for i, (gold, pre) in enumerate(zip(golds, preds)):
        if isinstance(gold, list):
            gold = gold[0]
        gold = str(gold).replace(" ", "").replace(";", ".")

        # SMILES <-> SELFIES. Text: the first 25 rows of the S2S file are SMILES->SELFIES
        # (gold and answer are SELFIES and get decoded). Multimodal: the official rule
        # (`i < 25 and 'SELFIES' in name`) would also decode the SMILES answers of
        # SELFIES转SMILES and make them all invalid; we decode only SMILES转SELFIES.
        if multimodal:
            decode = "SMILES转SELFIES" in name
        else:
            decode = i < 25 and "SELFIES" in name
        if decode:
            try:
                gold1 = sf.decoder(gold)
                if gold1 != "":
                    gold = gold1
            except Exception:
                pass
            try:
                pre = sf.decoder(pre)
                if pre == "":
                    pre = None
            except Exception:
                pre = None
        gold_list.append(gold)
        pred_list.append(pre)

    pred_can = [_canonical_pred(p, multimodal) for p in pred_list]
    gold_can = []
    for g in gold_list:
        c = canonicalize_molecule_smiles(g.strip())
        if c is None:
            notes.append(f"gold {g!r} is not a valid SMILES (the official script raises here)")
        gold_can.append(c)

    sims = tanimoto_list(pred_can, gold_can)
    n = len(sims)
    valid = sum(p is not None for p in pred_can)
    metrics = {"Tanimoto": sum(sims) / n if n else 0.0,
               "Valid Output Ratio": valid / n if n else 0.0}
    per_item = [{"Tanimoto": s, "valid": int(p is not None)} for s, p in zip(sims, pred_can)]
    return metrics, per_item, notes
