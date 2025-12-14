"""
Shared fixtures for pytest.
"""

import pytest
import pandas as pd
import numpy as np


@pytest.fixture(scope="session")
def sample_users_df():
    """Create a small sample users dataframe for testing."""
    np.random.seed(42)
    n_users = 100

    users = []
    for i in range(n_users):
        users.append({
            'user_id': f'user_{i}',
            'name': f'Test User {i}',
            'gender': np.random.choice(['male', 'female']),
            'age': np.random.randint(25, 45),
            'city': np.random.choice(['San Francisco', 'New York', 'Austin']),
            'job_title': np.random.choice(['Engineer', 'Designer', 'Manager']),
            'school': np.random.choice(['Stanford', 'MIT', 'Harvard']),
            'bio': f'This is a test bio for user {i}. I enjoy hiking and coffee.',
            'matching_pref_gender': np.random.choice(['male', 'female', 'both']),
            'matching_pref_age_min': 25,
            'matching_pref_age_max': 45,
            'matching_pref_use_location': False,
        })

    return pd.DataFrame(users)


@pytest.fixture(scope="session")
def sample_likes_df(sample_users_df):
    """Create sample likes dataframe for testing."""
    np.random.seed(42)

    user_ids = sample_users_df['user_id'].tolist()
    likes = []

    # each user likes 10-20 other users
    for user_id in user_ids:
        n_likes = np.random.randint(10, 20)
        liked_users = np.random.choice(
            [u for u in user_ids if u != user_id],
            size=min(n_likes, len(user_ids) - 1),
            replace=False
        )

        for liked_id in liked_users:
            likes.append({
                'user_id': user_id,
                'liked_user_id': liked_id,
                'action': np.random.choice(['like', 'superlike'], p=[0.9, 0.1]),
                'timestamp': pd.Timestamp('2024-01-01') + pd.Timedelta(days=np.random.randint(0, 365))
            })

    return pd.DataFrame(likes)


@pytest.fixture(scope="session")
def sample_matches_df(sample_likes_df):
    """Create sample matches from mutual likes."""
    likes_set = set(zip(sample_likes_df['user_id'], sample_likes_df['liked_user_id']))

    matches = []
    seen = set()

    for user_id, liked_id in likes_set:
        if (liked_id, user_id) in likes_set:
            pair = tuple(sorted([user_id, liked_id]))
            if pair not in seen:
                seen.add(pair)
                matches.append({
                    'user1_id': pair[0],
                    'user2_id': pair[1],
                    'matched_at': pd.Timestamp('2024-06-01')
                })

    return pd.DataFrame(matches) if matches else pd.DataFrame(columns=['user1_id', 'user2_id', 'matched_at'])
