from assertpy import assert_that

from colors_of_meaning.domain.model.authorship_report import (
    AuthorshipCorpus,
    AuthorshipHeldOut,
    AuthorshipReport,
    AuthorshipScalingPoint,
)


def _corpus() -> AuthorshipCorpus:
    return AuthorshipCorpus(
        authors_works=[("austen", 6), ("darwin", 4)],
        split_counts=[("train", 100), ("validation", 20), ("test", 30)],
    )


class TestAuthorshipCorpus:
    def test_should_count_the_qualifying_authors(self) -> None:
        assert_that(_corpus().author_count()).is_equal_to(2)

    def test_should_sum_the_works_across_authors(self) -> None:
        assert_that(_corpus().total_works()).is_equal_to(10)


def _corpus_holding_out(test_works_per_author: list) -> AuthorshipCorpus:
    return AuthorshipCorpus(
        authors_works=[("austen", 6), ("darwin", 4)],
        split_counts=[("test", 30)],
        test_works_per_author=test_works_per_author,
    )


class TestHeldOutWorks:
    def test_should_hold_out_one_work_per_author_when_every_author_holds_out_one(self) -> None:
        corpus = _corpus_holding_out([("austen", 1), ("darwin", 1)])

        assert_that(corpus.holds_out_one_work_per_author()).is_true()

    def test_should_not_hold_out_one_work_per_author_when_an_author_holds_out_two(self) -> None:
        corpus = _corpus_holding_out([("austen", 2), ("darwin", 1)])

        assert_that(corpus.holds_out_one_work_per_author()).is_false()

    def test_should_not_hold_out_one_work_per_author_when_an_author_is_split_by_paragraph(self) -> None:
        corpus = _corpus_holding_out([("austen", 0), ("darwin", 1)])

        assert_that(corpus.holds_out_one_work_per_author()).is_false()

    def test_should_not_hold_out_one_work_per_author_when_no_held_out_works_are_recorded(self) -> None:
        assert_that(_corpus().holds_out_one_work_per_author()).is_false()


class TestAuthorshipScalingPoint:
    def test_should_report_accuracy_relative_to_chance(self) -> None:
        point = AuthorshipScalingPoint(
            paragraphs_per_work=60, train_paragraphs=5340, mean_accuracy=0.09, std_accuracy=0.016
        )

        assert_that(point.times_chance(0.045)).is_equal_to(2.0)


class TestAuthorshipHeldOut:
    def test_should_carry_the_method_accuracy(self) -> None:
        row = AuthorshipHeldOut(method="color", representation_bits_per_document=78.1, accuracy=0.108, macro_f1=0.106)

        assert_that(row.accuracy).is_equal_to(0.108)


class TestAuthorshipReport:
    def test_should_carry_the_computed_chance(self) -> None:
        report = AuthorshipReport(corpus=_corpus(), held_out=[], chance=0.045, scaling=[])

        assert_that(report.chance).is_equal_to(0.045)
