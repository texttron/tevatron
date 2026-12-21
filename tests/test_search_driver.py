import pickle
from types import SimpleNamespace

import numpy as np

from tevatron.retriever.driver import search as search_driver


class _FakeSearcher:
    """Minimal inner-product searcher mimicking FAISS IndexFlatIP padding with -1."""

    def __init__(self, init_reps: np.ndarray):
        self.reps = None

    def add(self, p_reps: np.ndarray):
        self.reps = np.asarray(p_reps, dtype=np.float32)

    def search(self, q_reps: np.ndarray, k: int):
        scores = q_reps @ self.reps.T
        n_docs = self.reps.shape[0]
        order = np.argsort(-scores, axis=1)
        out_scores = np.full((q_reps.shape[0], k), -3.4028235e38, dtype=np.float32)
        out_indices = np.full((q_reps.shape[0], k), -1, dtype=np.int64)
        take = min(k, n_docs)
        out_scores[:, :take] = np.take_along_axis(scores, order[:, :take], axis=1)
        out_indices[:, :take] = order[:, :take]
        return out_scores, out_indices

    def batch_search(self, q_reps: np.ndarray, k: int, batch_size: int, quiet: bool = False):
        return self.search(q_reps, k)


def test_search_queries_clamps_depth_to_corpus_size():
    p_reps = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    q_reps = np.array([[1.0, 0.0]], dtype=np.float32)
    retriever = _FakeSearcher(p_reps)
    retriever.add(p_reps)
    args = SimpleNamespace(depth=10, batch_size=0, quiet=True)

    scores, psg_indices = search_driver.search_queries(retriever, q_reps, ["d0", "d1"], args)
    assert scores.shape == (1, 2)
    assert psg_indices.tolist() == [["d0", "d1"]]


def test_search_queries_by_shard_no_duplicate_wraparound_on_small_shards(tmp_path, monkeypatch):
    shard0 = tmp_path / "shard0.pkl"
    shard1 = tmp_path / "shard1.pkl"
    with open(shard0, "wb") as f:
        pickle.dump((np.array([[1.0, 0.0], [0.2, 0.0]], dtype=np.float32), ["p0", "p1"]), f)
    with open(shard1, "wb") as f:
        pickle.dump((np.array([[0.8, 0.0], [0.1, 0.0]], dtype=np.float32), ["p2", "p3"]), f)

    monkeypatch.setattr(search_driver, "FaissFlatSearcher", _FakeSearcher)
    q_reps = np.array([[1.0, 0.0]], dtype=np.float32)
    args = SimpleNamespace(depth=5, batch_size=0, quiet=True, cpu_search=True, gpu_float32=False)

    scores, psg_indices = search_driver.search_queries_by_shard([str(shard0), str(shard1)], q_reps, args)
    assert psg_indices.tolist() == [["p0", "p2", "p1", "p3"]]
    assert scores.shape == (1, 4)
