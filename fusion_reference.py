import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.preprocessing import StandardScaler

def neighbor_features(emb, gold, train, held):
    similarities = emb[held] @ emb[train].T
    near = np.argsort(-similarities, axis=1, kind="stable")[:, :5]
    similarity = np.take_along_axis(similarities, near, axis=1)
    values = gold[train][near]
    weights = np.maximum(similarity, .01)
    knn = (values * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
    return knn, similarity.mean(axis=1), values.std(axis=1)

def fusion(base, modifiers, gold, train, gated):
    n, dims, branches = base.shape
    result = np.empty((n, dims))
    for d in range(dims):
        # Qwen is reference logit. Learn a shared intercept per dimension for comparability.
        x = base[:, d, :]
        z = StandardScaler().fit(modifiers[train, d]).transform(modifiers[:, d])
        width = branches + (z.shape[1] if gated else 0)

        def predict(params, use):
            weights = np.zeros((len(use), branches))
            weights[:, 1:] = params[:branches - 1]
            if gated:
                weights[:, 1] += z[use] @ params[branches - 1:-1]
            return (x[use] * softmax(weights, axis=1)).sum(axis=1) + params[-1]

        def objective(params):
            residual = predict(params, train) - gold[train, d]
            smooth_mae = np.sqrt(residual**2 + .03**2).mean()
            return smooth_mae + .005 * (params[:-1]**2).sum()

        fit = minimize(objective, np.zeros(width), method="L-BFGS-B",
                       bounds=[(-4., 4.)] * (width - 1) + [(-.5, .5)])
        if not fit.success:
            raise RuntimeError(fit.message)
        result[:, d] = predict(fit.x, np.arange(n))
    return result
