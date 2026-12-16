from typing import List

from colors_of_meaning.domain.model.evaluation_sample import EvaluationSample
from colors_of_meaning.domain.service.classifier import Classifier


class FirstLabelClassifier(Classifier):
    def fit(self, samples: List[EvaluationSample]) -> None:
        self.first_label = samples[0].label

    def predict(self, samples: List[EvaluationSample]) -> List[int]:
        return [self.first_label for _ in samples]


class TestRepresentationBitsPerDocument:
    def test_should_report_no_representation_size_when_using_the_default(self) -> None:
        classifier = FirstLabelClassifier()
        classifier.fit([EvaluationSample(text="alpha", label=3, split="train")])

        assert classifier.representation_bits_per_document() is None
