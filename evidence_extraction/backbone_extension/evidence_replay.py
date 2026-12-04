"""Shared typed-evidence run fusion and calibration."""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from evaluate_aes import calibrate
from fusion_reference import fusion

def cems(probabilities, knn, cos, spread, encoder, gold, train):
    qwen = probabilities @ np.arange(1., 6.)
    entropy = -(probabilities * np.log(np.maximum(probabilities, 1e-30))).sum(-1)
    features = np.stack([np.broadcast_to(cos[:, None], gold.shape), spread, entropy], -1)
    base = np.stack([qwen, knn, encoder], axis=-1)
    gated = fusion(base, features, gold, train, True)
    corrected = gated.copy()
    for d in range(gold.shape[1]):
        other = np.delete(base, d, axis=1).reshape(len(gold), -1)
        z = StandardScaler().fit(other[train]).transform(other)
        model = Ridge(alpha=100).fit(z[train], gold[train, d] - gated[train, d])
        corrected[:, d] += model.predict(z)
    return calibrate(np.clip(corrected, 1., 5.), gold, train)

