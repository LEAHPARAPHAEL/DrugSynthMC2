"""MAST (Move-Average Sampling Technique) n-gram bookkeeping for HEURISTIC_MODE == 'mast_ngram'.

Tracks, per ring-substituted SMILES n-gram, the docking scores seen so far
for molecules containing it — used by smiles_gen.State.heuristic() to
bias move selection toward n-grams with historically better docking scores.
"""

import json
import logging

logger = logging.getLogger(__name__)


def load_update_mast(filename, ngram_list, kd):
    try:
        with open(filename, 'r') as f:
            mast_dict = json.load(f)

        if ngram_list is not None and kd is not None:
            for ngram in ngram_list:
                if ngram in mast_dict:
                    mast_dict[ngram].append(kd)
                else:
                    mast_dict[ngram] = [kd]

        with open(filename, 'w') as f:
            json.dump(mast_dict, f, indent=4)

    except FileNotFoundError:
        mast_dict = {}
        if ngram_list is not None and kd is not None:
            for ngram in ngram_list:
                mast_dict[ngram] = [kd]
        with open(filename, 'w') as f:
            json.dump(mast_dict, f, indent=4)

    except Exception:
        logger.exception("Error updating mast ngram file")


def calc_mast_ngram(mast_ngram_len, smiles):

    s = ''
    for i in range(len(smiles)):
        c = smiles[i]
        # substitute ring opening with X
        if c.isdigit() and smiles[:i+1].count(c) == 1:
            s += 'X'
        else:
            s += c
    logger.debug(f"Ring-substituted SMILES: {s}")
    ngram_s = list(set(s[i:mast_ngram_len+i] for i in range(len(s) - mast_ngram_len)))

    # ignore the mast ngrams that contain ring closure since this move is set fixed probabilities
    filtered_mast_ngrams = [ngram for ngram in ngram_s if not any(char.isdigit() for char in ngram)]

    return filtered_mast_ngrams
