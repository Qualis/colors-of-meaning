from typing import List, Tuple

import numpy as np

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.retriever import Retriever
from colors_of_meaning.infrastructure.evaluation.document_color_retrieval_core import (
    DocumentColorRetrievalCore,
)


class DocumentColorRetriever(Retriever):
    def __init__(self, core: DocumentColorRetrievalCore) -> None:
        self.core = core

    def fit(self, samples: List[EvaluationSample]) -> None:
        self.core.fit(samples)

    def search(self, query: EvaluationSample, k: int) -> List[Tuple[EvaluationSample, float]]:
        distances = next(self.core.distances_to_references(self.core.coordinates_of([query.text])))[0]
        ranked = np.argsort(distances, kind="stable")[: max(k, 0)]
        return [(self.core.reference_samples[index], float(distances[index])) for index in ranked]
