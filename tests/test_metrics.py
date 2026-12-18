import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from birdclef.metrics import macro_auroc


@pytest.fixture
def labels_and_scores():
    rng = np.random.default_rng(0)
    y = (rng.random((60, 3)) < 0.3).astype(int)
    return y, rng.random((60, 3))


def test_perfect_and_inverted_scores():
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    assert macro_auroc(y, y.astype(float)) == 1.0
    assert macro_auroc(y, 1.0 - y) == 0.0


def test_is_the_mean_of_per_species_auroc(labels_and_scores):
    y, scores = labels_and_scores
    expected = np.mean([roc_auc_score(y[:, i], scores[:, i]) for i in range(3)])
    assert macro_auroc(y, scores) == pytest.approx(expected)


def test_skips_species_without_positives_or_negatives(labels_and_scores):
    y, scores = labels_and_scores
    absent = np.zeros((len(y), 1), dtype=int)
    everywhere = np.ones((len(y), 1), dtype=int)
    y_more = np.hstack([y, absent, everywhere])
    scores_more = np.hstack([scores, np.random.default_rng(1).random((len(y), 2))])
    assert macro_auroc(y_more, scores_more) == macro_auroc(y, scores)


def test_nothing_to_score():
    assert macro_auroc(np.zeros((5, 2)), np.ones((5, 2))) == 0.0
