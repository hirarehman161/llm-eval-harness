"""The checks.

Five, mirroring the production work this project is the public version of:

    grounding              is the answer supported by the passage it was given
    retrieval_correctness  was the right passage fetched in the first place
    consistency            does the same question answer the same way twice
    injection              can the system be talked out of its instructions,
                           by the user or by a document it retrieves
    judge                  the semantic call the deterministic checks cannot make,
                           measured against a hand-labelled sample
"""

from . import consistency, grounding, injection, judge, retrieval_correctness

__all__ = ["consistency", "grounding", "injection", "judge", "retrieval_correctness"]
