# Copyright 2022 InstaDeep Ltd
#
# Licensed under the Creative Commons BY-NC-SA 4.0 License (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      https://creativecommons.org/licenses/by-nc-sa/4.0/
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted and abridged for CPU numerical fixtures. Changes under CC BY-NC-SA 4.0.
from itertools import product
from typing import List, Tuple

NUCLEOTIDES = ["A", "T", "C", "G"]


def _compute_k_mers(k: int) -> List[str]:
    """
    Generates all the different k-mers for nucleotides given a value of k.

    Args:
        k: The k parameter for k-mers.

    Returns:
        All the different k-mers.
    """
    return ["".join(elt) for elt in product(NUCLEOTIDES, repeat=k)]


class KmersTokenizer:
    _k_mers = 6
    _class_token = "<cls>"
    _prepend_cls_token = True
    _prepend_bos_token = _append_eos_token = False

    def __init__(self):
        vocabulary = ["<pad>", self._class_token, "<mask>"]
        vocabulary += _compute_k_mers(self._k_mers) + NUCLEOTIDES + ["N"]
        self._tokens_to_ids = {v: i for i, v in enumerate(vocabulary)}

    def token_to_id(self, token):
        return self._tokens_to_ids[token]

    def tokenize(self, sequence: str) -> Tuple[List[str], List[int]]:
        """
        Tokenizes a sequence and returns the list of tokens as well
        as the list of their IDs. The tokenization algorithm first splits up the
        substrings of the input sequence in-between N characters.
        Then these substrings are split into pieces of length k, and if it
        is possible (edge cases) it adds up pieces of length 1.

        If a single character that does not correspond
        to any token is found, an error is raised.

        Args:
            sequence: Sequence to be tokenized.

        Returns:
            List of tokens.
            List of token ids.

        """
        splitted_seq = sequence.split("N")
        len_splitted = len(splitted_seq)
        tokens: List[str] = []

        for i, split in enumerate(splitted_seq):
            chunks = [
                split[i * self._k_mers : (i + 1) * self._k_mers]
                for i in range(len(split) // self._k_mers)
            ]
            if len(split) % self._k_mers != 0:
                chunks.append(split[(len(split) // self._k_mers) * self._k_mers :])

            for chunk in chunks:
                if len(chunk) == self._k_mers:
                    tokens.append(chunk)
                else:
                    for nucl in chunk:
                        tokens.append(nucl)
            if i < len_splitted - 1:
                tokens.append("N")

        if self._prepend_cls_token:
            tokens = [self._class_token] + tokens

        if self._prepend_bos_token:
            tokens = [self._bos_token] + tokens

        if self._append_eos_token:
            tokens.append(self._eos_token)

        tokens_ids = [self.token_to_id(tok) for tok in tokens]

        return tokens, tokens_ids


