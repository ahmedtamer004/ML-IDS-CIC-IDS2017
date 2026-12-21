import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler


def split_dataset(X, y, test_size=0.30, seed=42, stratify=True):
    """Split features and labels into train and test sets with a fixed seed."""
    strat = y if stratify else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=strat
    )
    assert len(X_train) > 0 and len(X_test) > 0, "Split produced an empty set."
    return X_train, X_test, y_train, y_test


def scale_train_test(X_train, X_test):
    """Fit MinMaxScaler on training data only, then transform train and test."""
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    assert not np.isnan(X_train_scaled).any(), "NaN found after scaling X_train."
    assert not np.isnan(X_test_scaled).any(), "NaN found after scaling X_test."
    return X_train_scaled, X_test_scaled, scaler


def undersample_benign_train(X_train, y_train, normal_label=0, seed=42):
    """Undersample the Normal class in the training set only."""
    rng = np.random.default_rng(seed)
    y_arr = np.asarray(y_train)
    normal_idx = np.where(y_arr == normal_label)[0]
    attack_idx = np.where(y_arr != normal_label)[0]

    if len(attack_idx) == 0 or len(normal_idx) <= len(attack_idx):
        return X_train, y_train

    sampled_normal = rng.choice(normal_idx, size=len(attack_idx), replace=False)
    keep_idx = np.concatenate([sampled_normal, attack_idx])
    rng.shuffle(keep_idx)

    if hasattr(X_train, "iloc"):
        return X_train.iloc[keep_idx], y_train.iloc[keep_idx]
    return X_train[keep_idx], y_arr[keep_idx]