import numpy as np

def standardize(x, std_params=None):
    """
    Standardizes x across each dimension (axis=0).
    Returns the standardized array and the learned parameters (mu, sigma).
    """
    if std_params == None:
        mu = np.mean(x, axis=0)
        sigma = np.std(x, axis=0)        
        # Avoid division by zero in case a dimension has zero variance
        sigma[sigma == 0] = 1.0 
    else:
        mu, sigma = std_params 
        
    z = (x - mu) / sigma
    
    if std_params == None:
        return z, (mu, sigma)
    else:
        return z

def inverse_standardize(z, params):
    """
    Reverts standardized data back to original scale.
    """
    mu, sigma = params
    return z * sigma + mu

def l2_normalize(x):
    """
    Projects each sample (axis=1) to the unit hypersphere.
    Returns the normalized array and the original L2 norms.
    """
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    
    # Avoid division by zero for a zero-vector sample
    norms[norms == 0] = 1.0 
    
    y = x / norms
    return y

def knn_avg(test, train, labels, K, batch_size=2048):
    """
    For each row of `test`, find K nearest rows of `train`,
    and return the mean distance and mean label of those neighbors.

    Returns
    -------
    avg_dist  : (M,)   float64
    avg_label : (M,)   same dtype as `labels`
    """
    M, D = test.shape
    N = train.shape[0]
    k = min(K, N)

    train_sq = np.einsum('ij,ij->i', train, train)          # (N,)

    avg_dist  = np.empty(M, dtype=np.float64)
    avg_label = np.empty(M, dtype=np.result_type(labels, np.float64))

    rows = np.arange(batch_size)[:, None]                    # for fancy gather

    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        B = test[s:e]                                        # (b, D)
        b = e - s

        # (b, N) squared distances
        d2 = (np.einsum('ij,ij->i', B, B)[:, None]
              + train_sq[None, :]
              - 2.0 * (B @ train.T))
        np.maximum(d2, 0, out=d2)                            # clip round-off
        d  = np.sqrt(d2)                                     # (b, N)

        # Indices of the k smallest (unordered) per row
        idx = np.argpartition(d, kth=k-1, axis=1)[:, :k]     # (b, k)

        # Gather distances and labels for the k neighbors
        d_knn     = d[rows[:b], idx]                         # (b, k)
        label_knn = labels[idx]                              # (b, k)

        avg_dist[s:e]  = d_knn.mean(axis=1)
        avg_label[s:e] = label_knn.mean(axis=1)

    return avg_dist, avg_label

def knn_inverse_weighted_avg_(test, train, labels, K, batch_size=2048, dim=2): # python brute-force version
    """
    For each row of `test`, find K nearest rows of `train`.
    Returns the simple average distance, and the inverse-distance 
    weighted average of the labels.

    Returns
    -------
    avg_dist  : (M,)   float64
    avg_label : (M,)   float64
    """
    M, D = test.shape
    N = train.shape[0]
    k = min(K, N)
    
    # Small constant to prevent division by zero if distance == 0
    EPS = 1e-8

    train_sq = np.einsum('ij,ij->i', train, train)          # (N,)

    avg_dist  = np.empty(M, dtype=np.float64)
    avg_label = np.empty(M, dtype=np.float64)

    rows = np.arange(batch_size)[:, None]                    # for fancy gather

    for s in range(0, M, batch_size):
        e = min(s + batch_size, M)
        B = test[s:e]                                        # (b, D)
        b = e - s

        # (b, N) squared distances
        d2 = (np.einsum('ij,ij->i', B, B)[:, None]
              + train_sq[None, :]
              - 2.0 * (B @ train.T))
        np.maximum(d2, 0, out=d2)                            # clip round-off
        d  = np.sqrt(d2)                                     # (b, N)

        # Indices of the k smallest (unordered) per row
        idx = np.argpartition(d, kth=k-1, axis=1)[:, :k]     # (b, k)

        # Gather distances and labels for the k neighbors
        d_knn     = d[rows[:b], idx]                         # (b, k)
        label_knn = labels[idx].astype(np.float64)           # (b, k)

        # 1. Simple average distance (as before)
        avg_dist[s:e]  = d_knn.mean(axis=1)

        # 2. Inverse-distance weighted average label
        weights = 1.0 / (d_knn**dim + EPS)                        # (b, k)
        
        # Weighted sum of labels divided by sum of weights
        weighted_sum = np.sum(weights * label_knn, axis=1)
        sum_weights  = np.sum(weights, axis=1)
        
        avg_label[s:e] = weighted_sum / sum_weights

    return avg_dist, avg_label

from usearch.index import Index
def knn_inverse_weighted_avg(test, train, labels, K, dim=2):
    """
    For each row of `test`, find K nearest rows of `train` using USearch.
    Returns the simple average distance, and the inverse-distance 
    weighted average of the labels.
    """
    M, D = test.shape
    N = train.shape[0]
    k = min(K, N)
    
    # Small constant to prevent division by zero if distance == 0
    EPS = 1e-8

    # 1. Initialize USearch Index
    # 'l2sq' is the squared Euclidean distance metric
    index = Index(ndim=D, metric='l2sq')

    # 2. Add training data to the index
    # USearch maps vectors to integer keys; we use the array indices
    keys = np.arange(N, dtype=np.uint64)
    index.add(keys, train)

    # 3. Perform batched search
    # USearch automatically parallelizes this across available CPU cores
    matches = index.search(test, count=k)

    # Extract indices and distances as NumPy arrays (shape: M x k)
    idx = np.array(matches.keys)
    d2_knn = np.array(matches.distances)

    # USearch 'l2sq' returns squared distances; take sqrt to get standard L2
    d_knn = np.sqrt(np.maximum(d2_knn, 0))

    # Gather labels for the k neighbors
    label_knn = labels[idx].astype(np.float64)

    # 4. Simple average distance
    avg_dist = d_knn.mean(axis=1)

    # 5. Inverse-distance weighted average label
    weights = 1.0 / (d_knn**dim + EPS)
    
    # Weighted sum of labels divided by sum of weights
    weighted_sum = np.sum(weights * label_knn, axis=1)
    sum_weights = np.sum(weights, axis=1)
    
    avg_label = weighted_sum / sum_weights

    return avg_dist, avg_label

# If I want to use it as (train, train, labels, K, dim=2) Then each train point will find itself as its 1-nearest neighbor. I want to exclude the self-point from the K.
def knn_inverse_weighted_avg_no_self(test, train, labels, K, dim=2):
    M, D = test.shape
    N = train.shape[0]
    
    # 1. Ask for K + 1 neighbors to account for the self-match
    k = min(K + 1, N)
    EPS = 1e-8

    index = Index(ndim=D, metric='l2sq')
    keys = np.arange(N, dtype=np.uint64)
    index.add(keys, train)

    matches = index.search(test, count=k)

    idx = np.array(matches.keys)
    d2_knn = np.array(matches.distances)

    # 2. Slice out the 1st neighbor (column 0) if test IS train
    # This keeps only neighbors 2 through K+1
    idx = idx[:, 1:]
    d2_knn = d2_knn[:, 1:]

    d_knn = np.sqrt(np.maximum(d2_knn, 0))
    label_knn = labels[idx].astype(np.float64)

    avg_dist = d_knn.mean(axis=1)

    weights = 1.0 / (d_knn**dim + EPS)
    weighted_sum = np.sum(weights * label_knn, axis=1)
    sum_weights = np.sum(weights, axis=1)
    
    avg_label = weighted_sum / sum_weights

    return avg_dist, avg_label

def find_nearest_neighbors(test, train, label_train):
    """
    Finds the nearest neighbor in the train set for each point in the test set.
    
    Args:
        test (np.ndarray): 2D array of shape (1000, 512)
        train (np.ndarray): 2D array of shape (10000, 512)
        label_train (np.ndarray): 1D array of shape (10000,)
        
    Returns:
        tuple: (distances, nearest_labels)
            distances (np.ndarray): 1D array of shape (1000,) - L2 squared distances
            nearest_labels (np.ndarray): 1D array of shape (1000,) - labels of nearest neighbors
    """
    # Ensure inputs are contiguous and properly typed
    test_vectors = np.ascontiguousarray(test, dtype=np.float32)
    train_vectors = np.ascontiguousarray(train, dtype=np.float32)
    train_labels = np.ascontiguousarray(label_train, dtype=np.int64)
    
    # Get dimensions
    n_test, ndim = test_vectors.shape
    
    # Initialize USearch index
    index = Index(ndim=ndim, metric='l2sq')
    
    # Add training data to the index.
    # Keys are the indices (0 to 9999), vectors are the train data.
    keys = np.arange(len(train_vectors), dtype=np.int64)
    index.add(keys=keys, vectors=train_vectors)
    
    # Search for the nearest neighbor (k=1)
    results = index.search(test_vectors, count=1)
    
    # Extract distances and keys (results come in shape (1000, 1))
    distances = results.distances.flatten()
    nearest_indices = results.keys.flatten()
    
    # Map the returned indices back to the actual labels
    nearest_labels = train_labels[nearest_indices]
    distances = np.sqrt(distances)
    return distances, nearest_labels

# tabpfn
from tabpfn import TabPFNRegressor
import os
os.environ["TABPFN_TOKEN"] = "tabpfn_sk_e2uvwoh4c96nqTvP-ZRhDCkeWkVCc5Lg_Ksi3myClm4"
# note: I needed to first lunch tabpfn from terminal ipython

from sklearn.linear_model import LinearRegression
from tabicl import TabICLRegressor

class S_Learner_TabPFN:
    """
    see: https://chatgpt.com/c/6a7b9ae8-4198-83ea-a1cc-2f2a123bee4a 
    
    S-Learner using TabPFNRegressor.

    A single outcome model is fitted:
        E[Y | X, T]

    Treatment T is appended to X as an additional feature.

    CATE is estimated as:
        mu(X, T=1) - mu(X, T=0)
    """

    def __init__(self, device="auto", method="tabpfn", n_estimators="auto"):
        if method == "tabpfn":
            self.model = TabPFNRegressor(device=device, n_estimators=n_estimators, random_state=42)
        elif method == "tabicl":
            self.model = TabICLRegressor(device=device, n_estimators=n_estimators, random_state=42)         
        elif method == "linear":
            self.model = LinearRegression()
        else:
            print('ERROR: unknown model.')

    def fit(self, X, t, y):
        X = np.asarray(X)
        t = np.asarray(t).reshape(-1, 1)
        y = np.asarray(y)

        # Add treatment as an additional feature.
        X_with_treatment = np.hstack([X, t])

        self.model.fit(X_with_treatment, y)

        return self

    def fit_(self, X, y):
        X = np.asarray(X)        
        y = np.asarray(y)

        self.model.fit(X, y)

        return self
    
    def predict_outcome(self, X, treatment):
        X = np.asarray(X)

        treatment_col = np.full(
            (X.shape[0], 1),
            treatment,
            dtype=X.dtype,
        )

        X_with_treatment = np.hstack([X, treatment_col])

        return self.model.predict(X_with_treatment)

    def predict_outcome_(self, X):
        X = np.asarray(X)        
        return self.model.predict(X)
        
    def estimate_cate(self, X, effect_only=True):
        """
        Estimate CATE for each row in X.
        """
        y1_hat = self.predict_outcome(X, treatment=1)
        y0_hat = self.predict_outcome(X, treatment=0)

        if effect_only:
            return y1_hat - y0_hat
        else:
            return y1_hat, y0_hat

    def estimate_cate2(self, X1, X0):
        """
        Estimate CATE for each row in X. X1 and X2 are different embedding generated by T=0 or 1.
        """
        y1_hat = self.predict_outcome_(X1)
        y0_hat = self.predict_outcome_(X0)

        return y1_hat - y0_hat
    
    def estimate_ate(self, X, effect_only=True):
        """
        Estimate ATE by averaging the estimated CATEs.
        """
        if effect_only:
            cate_hat = self.estimate_cate(X)
            return np.mean(cate_hat)
        else:
            y1_hat, y0_hat = self.estimate_cate(X, effect_only=False)
            cate_hat = y1_hat - y0_hat
            return np.mean(cate_hat), y1_hat, y0_hat

    def estimate_ate2(self, X1, X2):
        """
        Estimate ATE by averaging the estimated CATEs. X1 and X2 are different embedding generated by T=0 or 1.
        """
        cate_hat = self.estimate_cate2(X1, X2)
        return np.mean(cate_hat)
    
    def fit__(self, X, t, y): # add interactions terms
        X = np.asarray(X)
        t = np.asarray(t).reshape(-1, 1)
        y = np.asarray(y)

        X_with_treatment = np.hstack([
            X,
            t,
            X * t,
        ])

        self.model.fit(X_with_treatment, y)

        return self

    def estimate_cate__(self, X): # add interactions terms
        X = np.asarray(X)
        n = X.shape[0]

        X_treated = np.hstack([
            X,
            np.ones((n, 1)),
            X,                       # X * T when T=1
        ])

        X_control = np.hstack([
            X,
            np.zeros((n, 1)),
            np.zeros_like(X),        # X * T when T=0
        ])

        y1_hat = self.model.predict(X_treated)
        y0_hat = self.model.predict(X_control)

        return y1_hat - y0_hat

def get_linear_fit_string(x, y, precision=3):
    """
    Fits a linear model y = wx + b and returns a formatted string 
    containing the equation and Pearson's r.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    
    # Calculate means
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    
    # Calculate deviations
    x_diff = x - x_mean
    y_diff = y - y_mean
    
    # Sum of squares
    SS_xx = np.sum(x_diff ** 2)
    SS_xy = np.sum(x_diff * y_diff)
    SS_yy = np.sum(y_diff ** 2)
    
    # Slope (w) and Intercept (b)
    w = SS_xy / SS_xx
    b = y_mean - w * x_mean
    
    # Pearson's r
    r = SS_xy / np.sqrt(SS_xx * SS_yy)
    
    # Format the string to handle negative intercepts cleanly
    sign = '-' if b < 0 else '+'
    b_abs = abs(b)
    
    return f"y = {w:.{precision}f}x {sign} {b_abs:.{precision}f} (Pearson's r={r:.{precision}f})"
