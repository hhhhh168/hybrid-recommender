"""
Tests for recommendation models.
"""

import pytest
from pathlib import Path

from src.models import CollaborativeFilteringRecommender, NLPRecommender, HybridRecommender


class TestCollaborativeFiltering:
    """Tests for the CF recommender."""

    def test_fit_creates_matrix(self, sample_users_df, sample_likes_df):
        model = CollaborativeFilteringRecommender(n_similar_users=10, min_interactions=2)
        model.fit(sample_likes_df, sample_users_df)

        assert model.user_item_matrix is not None
        assert model.user_item_matrix.shape[0] > 0

    def test_recommend_returns_results(self, sample_users_df, sample_likes_df):
        model = CollaborativeFilteringRecommender(n_similar_users=10, min_interactions=2)
        model.fit(sample_likes_df, sample_users_df)

        user_id = sample_users_df['user_id'].iloc[0]
        recs = model.recommend(user_id, k=5)

        assert len(recs) <= 5
        assert all(isinstance(r, tuple) and len(r) == 2 for r in recs)

    def test_recommend_excludes_already_liked(self, sample_users_df, sample_likes_df):
        model = CollaborativeFilteringRecommender(n_similar_users=10, min_interactions=2)
        model.fit(sample_likes_df, sample_users_df)

        user_id = sample_users_df['user_id'].iloc[0]
        already_liked = set(sample_likes_df[sample_likes_df['user_id'] == user_id]['liked_user_id'])
        recs = model.recommend(user_id, k=10)

        rec_ids = {r[0] for r in recs}
        assert rec_ids.isdisjoint(already_liked)

    def test_score_returns_dict(self, sample_users_df, sample_likes_df):
        model = CollaborativeFilteringRecommender(n_similar_users=10, min_interactions=2)
        model.fit(sample_likes_df, sample_users_df)

        user_id = sample_users_df['user_id'].iloc[0]
        candidates = sample_users_df['user_id'].iloc[1:4].tolist()
        scores = model.score(user_id, candidates)

        assert isinstance(scores, dict)
        assert len(scores) == len(candidates)

    def test_save_and_load(self, sample_users_df, sample_likes_df, tmp_path):
        model = CollaborativeFilteringRecommender(n_similar_users=10, min_interactions=2)
        model.fit(sample_likes_df, sample_users_df)

        model_path = tmp_path / "cf_model.pkl"
        model.save(model_path)
        assert model_path.exists()

        loaded = CollaborativeFilteringRecommender()
        loaded.load(model_path)

        # should produce same recommendations
        user_id = sample_users_df['user_id'].iloc[0]
        orig_recs = model.recommend(user_id, k=5)
        loaded_recs = loaded.recommend(user_id, k=5)

        assert [r[0] for r in orig_recs] == [r[0] for r in loaded_recs]


class TestNLPRecommender:
    """Tests for the NLP recommender."""

    @pytest.mark.slow
    def test_fit_creates_embeddings(self, sample_users_df):
        model = NLPRecommender(model_name='all-MiniLM-L6-v2')
        model.fit(sample_users_df)

        assert model.embeddings is not None
        assert len(model.embeddings) == len(sample_users_df)

    @pytest.mark.slow
    def test_recommend_returns_results(self, sample_users_df):
        model = NLPRecommender(model_name='all-MiniLM-L6-v2')
        model.fit(sample_users_df)

        user_id = sample_users_df['user_id'].iloc[0]
        recs = model.recommend(user_id, k=5)

        assert len(recs) == 5
        assert user_id not in [r[0] for r in recs]

    @pytest.mark.slow
    def test_scores_are_bounded(self, sample_users_df):
        model = NLPRecommender(model_name='all-MiniLM-L6-v2')
        model.fit(sample_users_df)

        user_id = sample_users_df['user_id'].iloc[0]
        candidates = sample_users_df['user_id'].iloc[1:4].tolist()
        scores = model.score(user_id, candidates)

        # cosine similarity should be between -1 and 1
        for score in scores.values():
            assert -1 <= score <= 1


class TestHybridRecommender:
    """Tests for the hybrid recommender."""

    @pytest.mark.slow
    def test_fit_trains_both_models(self, sample_users_df, sample_likes_df):
        model = HybridRecommender(cf_weight=0.6, nlp_weight=0.4)
        model.fit(sample_likes_df, sample_users_df)

        assert model.cf_model is not None
        assert model.nlp_model is not None

    @pytest.mark.slow
    def test_recommend_combines_signals(self, sample_users_df, sample_likes_df):
        model = HybridRecommender(cf_weight=0.6, nlp_weight=0.4)
        model.fit(sample_likes_df, sample_users_df)

        user_id = sample_users_df['user_id'].iloc[0]
        recs = model.recommend(user_id, k=5)

        assert len(recs) <= 5
        # scores should be weighted combination
        assert all(0 <= r[1] <= 1 for r in recs)
