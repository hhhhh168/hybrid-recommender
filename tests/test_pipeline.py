"""
Tests for data loading and preprocessing pipeline.
"""

import pytest
import pandas as pd

from src.data_loader import DataLoader
from src.preprocessing import DataPreprocessor


class TestDataPreprocessor:
    """Tests for the preprocessing pipeline."""

    def test_create_interaction_matrix(self, sample_users_df, sample_likes_df):
        loader = DataLoader.__new__(DataLoader)  # skip __init__
        preprocessor = DataPreprocessor(loader)

        matrix, user_to_idx, idx_to_user = preprocessor.create_user_interaction_matrix(
            sample_likes_df, sample_users_df
        )

        assert matrix.shape[0] == matrix.shape[1]
        assert matrix.nnz > 0
        assert len(user_to_idx) == len(idx_to_user)

    def test_temporal_split_ordering(self, sample_likes_df):
        loader = DataLoader.__new__(DataLoader)
        preprocessor = DataPreprocessor(loader)

        train, test = preprocessor.train_test_split_temporal(sample_likes_df, test_size=0.2)

        # train should be before test chronologically
        assert train['timestamp'].max() <= test['timestamp'].min()
        assert len(train) + len(test) == len(sample_likes_df)

    def test_profile_text_creation(self, sample_users_df):
        loader = DataLoader.__new__(DataLoader)
        preprocessor = DataPreprocessor(loader)

        profiles = preprocessor.create_profile_text(sample_users_df)

        assert len(profiles) == len(sample_users_df)
        assert all(isinstance(p, str) and len(p) > 0 for p in profiles)

    def test_interaction_features(self, sample_users_df, sample_likes_df, sample_matches_df):
        loader = DataLoader.__new__(DataLoader)
        preprocessor = DataPreprocessor(loader)

        features = preprocessor.create_interaction_features(
            sample_users_df, sample_likes_df, sample_matches_df
        )

        assert len(features) == len(sample_users_df)
        assert 'likes_given' in features.columns
        assert 'likes_received' in features.columns


class TestDataLoader:
    """Basic sanity tests for DataLoader."""

    def test_loader_initializes(self):
        # just check the class can be instantiated
        # actual file loading tested separately with real data
        loader = DataLoader()
        assert hasattr(loader, 'data_dir')
