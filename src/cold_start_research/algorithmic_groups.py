"""Train-only, non-neural grouped recommenders on fixed cold-start episodes.

Public API: TrainingContext(...).fit(spec, seed).predict(support_items,
support_labels, candidates) returns (scores, scalar diagnostics). Prediction never
accepts query labels. All item statistics, SVD vectors and centroids use TRAIN.

LastFM labels=0 are generated negatives, not verified dislikes. Raw profiles and
item similarity use positives only. The residual profile and support-fit selector
explicitly use the provided sampled zeros as a contrast, not as real dislikes.
LastFM popularity scores are positive-user frequencies, NOT calibrated query
probabilities. Consequently probability RMSE should not be inferred from them.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

import numpy as np
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 1e-12)


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    p = np.exp(x - np.max(x))
    return p / p.sum()


def _entropy(weights):
    if len(weights) < 2:
        return 0.0
    p = weights[weights > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(weights)))


def _spherical_kmeans(x, k, seed, repeats=5, max_iter=100):
    """Cosine assignments and normalized-centroid updates, including zero rows."""
    x = _unit(x)
    best = None
    for repeat in range(repeats):
        km = KMeans(n_clusters=k, n_init=1, random_state=seed + repeat)
        km.fit(x)
        centers = _unit(km.cluster_centers_)
        previous = None
        for _ in range(max_iter):
            labels = np.argmax(x @ centers.T, axis=1)
            if previous is not None and np.array_equal(labels, previous):
                break
            previous = labels.copy()
            for group in range(k):
                selected = x[labels == group]
                if len(selected):
                    centers[group] = _unit(selected.mean(axis=0))
        objective = float(np.sum((x * centers[labels]).sum(axis=1)))
        if best is None or objective > best[0]:
            best = objective, labels.copy(), centers.copy()
    return best[1], best[2]


class TrainingContext:
    """Immutable TRAIN evidence with reusable profile, clustering and kNN caches.

    Centroid fitting uses each training user's supplied support (first 20 rows),
    so it sees the same information budget as the primary held-out task. Group
    item statistics use all support+query observations of TRAIN users. These are
    legitimate training targets, never held-out user labels.
    """

    def __init__(self, dataset, episodes, num_items, content=None, seed=2020,
                 svd_dim=16):
        if dataset not in ('movielens', 'lastfm'):
            raise ValueError('Unsupported dataset: ' + str(dataset))
        self.dataset = dataset
        self.num_items = int(num_items)
        self.content = content
        self.seed = int(seed)
        self.svd_dim = int(svd_dim)
        self.episodes = []
        all_rows, all_items, all_labels = [], [], []
        users = []
        for row_index, (sx, sy, qx, qy) in enumerate(episodes):
            sx, sy, qx, qy = [np.asarray(v) for v in (sx, sy, qx, qy)]
            sx, qx = sx.astype(np.int64), qx.astype(np.int64)
            sy, qy = sy.astype(np.float64), qy.astype(np.float64)
            if sx.ndim != 2 or qx.ndim != 2 or sx.shape[1] != 2 or qx.shape[1] != 2:
                raise ValueError('Expected [item_id,user_id] episode arrays')
            if not len(sx) or len(sx) != len(sy) or len(qx) != len(qy):
                raise ValueError('Invalid episode lengths')
            uid = int(sx[0, 1])
            if not np.all(sx[:, 1] == uid) or not np.all(qx[:, 1] == uid):
                raise ValueError('Mixed users in an episode')
            items = np.concatenate((sx[:, 0], qx[:, 0]))
            labels = np.concatenate((sy, qy))
            if len(np.unique(items)) != len(items):
                raise ValueError('Duplicate item / support-query overlap in TRAIN')
            if np.any(items < 0) or np.any(items >= num_items) or not np.isfinite(labels).all():
                raise ValueError('Invalid TRAIN values')
            if dataset == 'lastfm' and not np.isin(labels, [0, 1]).all():
                raise ValueError('LastFM expects binary archive labels')
            if dataset == 'movielens' and (np.any(labels < 1) or np.any(labels > 5)):
                raise ValueError('MovieLens expects ratings 1..5')
            self.episodes.append((sx.copy(), sy.copy(), qx.copy(), qy.copy()))
            users.append(uid)
            all_rows.extend([row_index] * len(items))
            all_items.extend(items.tolist())
            all_labels.extend(labels.tolist())
        if not users or len(set(users)) != len(users):
            raise ValueError('Need nonempty, unique TRAIN users')
        self.num_users = len(users)
        self.users = np.asarray(users, dtype=np.int64)
        self.rows = np.asarray(all_rows, dtype=np.int64)
        self.items = np.asarray(all_items, dtype=np.int64)
        self.labels = np.asarray(all_labels, dtype=np.float64)
        self.counts = np.bincount(self.items, minlength=num_items).astype(float)
        self.sums = np.bincount(self.items, weights=self.labels, minlength=num_items)
        self.global_mean = float(np.mean(self.labels))
        self.raw_mean = np.divide(self.sums, self.counts,
                                  out=np.full(num_items, self.global_mean),
                                  where=self.counts > 0)
        positive = self.labels >= (4 if dataset == 'movielens' else .5)
        self.positive_counts = np.bincount(self.items[positive], minlength=num_items).astype(float)
        self.positive_frequency = self.positive_counts / self.num_users
        self.positive_matrix = sparse.csr_matrix(
            (np.ones(int(positive.sum())), (self.rows[positive], self.items[positive])),
            shape=(self.num_users, num_items), dtype=np.float64)
        self._vectors = {}
        self._profiles = {}
        self._clusters = {}
        self._groups = {}
        self._knn = {}
        self._bias = {}

    def base(self, smoothing=10.0):
        smoothing = float(smoothing)
        if smoothing < 0:
            raise ValueError('Negative smoothing')
        if self.dataset == 'lastfm':
            return self.positive_frequency.copy()
        return np.divide(self.sums + smoothing * self.global_mean,
                         self.counts + smoothing,
                         out=np.full(self.num_items, self.global_mean),
                         where=(self.counts + smoothing) > 0)

    def item_vectors(self, profile):
        family = 'genre' if profile.startswith('genre') else 'svd'
        if family in self._vectors:
            return self._vectors[family]
        if family == 'genre':
            if self.dataset != 'movielens' or self.content is None:
                raise ValueError('Genre profiles require MovieLens content metadata')
            size = int(self.content['vocab_sizes']['genre'])
            vectors = np.zeros((self.num_items, size), dtype=np.float64)
            for item, fields in enumerate(self.content['items']):
                genres = fields['genre']
                if isinstance(genres, (int, np.integer)):
                    genres = [genres]
                if genres:
                    vectors[item, np.asarray(genres, dtype=int)] = 1.0 / len(genres)
        else:
            rank = min(self.svd_dim, self.num_users - 1, self.num_items - 1)
            if rank < 1 or not self.positive_matrix.nnz:
                raise ValueError('Too little positive TRAIN evidence for SVD')
            # TF-IDF-like inverse user frequency reduces domination of common items.
            idf = np.log((1 + self.num_users) / (1 + self.positive_counts)) + 1
            matrix = self.positive_matrix.multiply(idf).tocsr()
            svd = TruncatedSVD(n_components=rank, random_state=self.seed, n_iter=7)
            svd.fit(matrix)
            vectors = svd.components_.T.copy()
            vectors[self.counts == 0] = 0
        self._vectors[family] = vectors
        return vectors

    def profile(self, items, labels, name):
        if name not in ('svd', 'svd_residual', 'genre', 'genre_residual'):
            raise ValueError('Unsupported profile ' + str(name))
        items = np.asarray(items, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.float64)
        vectors = self.item_vectors(name)[items]
        if name.endswith('_residual'):
            reference = self.raw_mean[items] if self.dataset == 'movielens' else self.raw_mean[items]
            weights = labels - reference
            # Denominator is observed evidence; unobserved entries are never zero labels.
            return (vectors * weights[:, None]).sum(axis=0) / max(1, len(items))
        if self.dataset == 'lastfm':
            selected = labels > 0
            return vectors[selected].mean(axis=0) if selected.any() else np.zeros(vectors.shape[1])
        if name == 'genre':
            # Average observed rating per genre, centered around overall rating level.
            mass = vectors.sum(axis=0)
            return np.divide((vectors * labels[:, None]).sum(axis=0), mass,
                             out=np.full(vectors.shape[1], self.global_mean), where=mass > 0) - self.global_mean
        # Weighted positive item representation, no interpretation of missing entries.
        weights = np.maximum(labels - 3, 0)
        return (vectors * weights[:, None]).sum(axis=0) / max(1.0, weights.sum())

    def training_profiles(self, name):
        if name not in self._profiles:
            raw = np.stack([self.profile(sx[:20, 0], sy[:20], name)
                            for sx, sy, _, _ in self.episodes])
            # Scale learned only from TRAIN. Cosine normalizes rows afterwards.
            scale = np.std(raw, axis=0)
            scale[scale < 1e-8] = 1
            self._profiles[name] = (raw / scale, scale)
        return self._profiles[name]

    def clusters(self, profile, k, distance, seed, random_groups=False):
        key = profile, int(k), distance, int(seed), bool(random_groups)
        if key in self._clusters:
            return self._clusters[key]
        x, scale = self.training_profiles(profile)
        if k < 1 or k > self.num_users:
            raise ValueError('n_groups outside TRAIN user count')
        if distance == 'cosine':
            labels, centers = _spherical_kmeans(x, k, seed)
            fit_x = _unit(x)
        elif distance == 'euclidean':
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(x)
            centers = km.cluster_centers_
            fit_x = x
        else:
            raise ValueError('Unknown distance ' + str(distance))
        # Preserve empirical meaningful-cluster sizes, but destroy membership.
        if random_groups:
            labels = np.random.default_rng(seed + 104729).permutation(labels)
        d = self.distances(fit_x, centers, distance)
        selected = d[np.arange(len(d)), np.argmin(d, axis=1)]
        scale_distance = max(float(np.median(selected[selected > 1e-12])) if np.any(selected > 1e-12) else 1., 1e-8)
        result = labels, centers, scale, scale_distance
        self._clusters[key] = result
        return result

    @staticmethod
    def distances(x, centers, distance):
        if distance == 'cosine':
            return np.maximum(0, 1 - _unit(x) @ _unit(centers).T)
        return np.maximum(0, ((np.asarray(x)[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2))

    def group_stats(self, profile, k, distance, seed, random_groups=False):
        key = profile, int(k), distance, int(seed), bool(random_groups)
        if key not in self._groups:
            labels, centers, scale, dist_scale = self.clusters(*key)
            assigned = labels[self.rows]
            flat = assigned * self.num_items + self.items
            counts = np.bincount(flat, minlength=k * self.num_items).reshape(k, self.num_items).astype(float)
            if self.dataset == 'movielens':
                residual = self.labels - self.raw_mean[self.items]
                sums = np.bincount(flat, weights=residual,
                                   minlength=k * self.num_items).reshape(k, self.num_items)
            else:
                sums = np.bincount(flat, weights=self.labels,
                                   minlength=k * self.num_items).reshape(k, self.num_items)
            sizes = np.bincount(labels, minlength=k).astype(float)
            self._groups[key] = (counts, sums, sizes, centers, scale, dist_scale)
        return self._groups[key]

    def fit(self, spec, seed=2020):
        return FittedRecommender(self, dict(spec), int(seed))


class FittedRecommender:
    def __init__(self, context, spec, seed):
        self.context, self.spec, self.seed = context, spec, seed
        self.method = spec.get('method', 'group')
        self.base_scores = context.base(spec.get('base_smoothing', 10))
        self.smoothing = float(spec.get('smoothing', 10))
        self.alpha = float(spec.get('alpha', 1))
        self.temperature = float(spec.get('temperature', 1))
        if self.smoothing < 0 or not 0 <= self.alpha <= 1 or self.temperature <= 0:
            raise ValueError('Invalid smoothing/alpha/temperature')
        if self.method not in ('popularity', 'mean_rating', 'shrunk_mean', 'bias', 'item_knn', 'group'):
            raise ValueError('Unknown method ' + str(self.method))
        if self.method in ('mean_rating', 'shrunk_mean', 'bias') and context.dataset != 'movielens':
            raise ValueError('Explicit rating baseline is only defined for MovieLens')
        if self.method == 'group':
            self.profile_name = spec.get('profile', 'svd_residual')
            self.k = int(spec.get('n_groups', 10))
            self.distance = spec.get('distance', 'euclidean')
            self.assignment = spec.get('assignment', 'soft')
            if self.assignment not in ('hard', 'soft', 'top2', 'support_fit'):
                raise ValueError('Unsupported assignment ' + str(self.assignment))
            self.random_groups = bool(spec.get('random_groups', False))
            (self.group_counts, self.group_sums, self.group_sizes, self.centers,
             self.profile_scale, self.distance_scale) = context.group_stats(
                self.profile_name, self.k, self.distance, seed, self.random_groups)
            if context.dataset == 'movielens':
                self.corrections = np.divide(self.group_sums,
                    self.group_counts + self.smoothing,
                    out=np.zeros_like(self.group_sums),
                    where=(self.group_counts + self.smoothing) > 0)
                self.evidence = self.group_counts
            else:
                denominator = self.group_sizes[:, None] + self.smoothing
                probabilities = np.divide(
                    self.group_sums + self.smoothing * context.positive_frequency,
                    denominator, out=np.broadcast_to(context.positive_frequency,
                    self.group_sums.shape).copy(), where=denominator > 0)
                self.corrections = probabilities - context.positive_frequency
                self.evidence = self.group_sums
            # Exact invariant: one group is the global model, including ties.
            if self.k == 1:
                self.corrections.fill(0.0)
        elif self.method == 'item_knn':
            self.neighbors = int(spec.get('neighbors', 20))
            overlap_shrink = float(spec.get('overlap_shrink', 10))
            if self.neighbors < 1 or overlap_shrink < 0:
                raise ValueError('Invalid kNN settings')
            cache_key = overlap_shrink
            if cache_key not in context._knn:
                gram = (context.positive_matrix.T @ context.positive_matrix).tocoo()
                norm = np.sqrt(context.positive_counts)
                values = gram.data / np.maximum(norm[gram.row] * norm[gram.col], 1e-12)
                values *= gram.data / (gram.data + overlap_shrink)
                similarity = sparse.csr_matrix((values, (gram.row, gram.col)),
                                                shape=(context.num_items, context.num_items))
                similarity.setdiag(0); similarity.eliminate_zeros()
                context._knn[cache_key] = similarity
            self.similarity = context._knn[cache_key]
        elif self.method == 'bias':
            regularization = float(spec.get('bias_regularization', 10))
            if regularization <= 0:
                raise ValueError('Bias regularization must be positive')
            if regularization not in context._bias:
                ub = np.zeros(context.num_users); ib = np.zeros(context.num_items)
                uc = np.bincount(context.rows, minlength=context.num_users)
                for _ in range(15):
                    ub = np.bincount(context.rows,
                        weights=context.labels - context.global_mean - ib[context.items],
                        minlength=context.num_users) / (uc + regularization)
                    ib = np.bincount(context.items,
                        weights=context.labels - context.global_mean - ub[context.rows],
                        minlength=context.num_items) / (context.counts + regularization)
                context._bias[regularization] = ib
            self.item_bias = context._bias[regularization]
            self.bias_regularization = regularization

    def _weights(self, support_items, support_labels):
        ctx = self.context
        vector = ctx.profile(support_items, support_labels, self.profile_name) / self.profile_scale
        distance = ctx.distances(vector[None, :], self.centers, self.distance)[0]
        if self.random_groups:
            # Explicit random assignment independent of the target/query and profile.
            record = json.dumps([self.seed, sorted(support_items.tolist())], separators=(',', ':'))
            random_seed = int.from_bytes(hashlib.sha256(record.encode()).digest()[:8], 'little')
            rng = np.random.default_rng(random_seed)
            weights = rng.dirichlet(np.maximum(self.group_sizes, 1) / max(1., self.group_sizes.mean()))
            if self.assignment == 'hard':
                chosen = rng.choice(self.k, p=self.group_sizes / self.group_sizes.sum())
                weights = np.eye(self.k)[chosen]
        elif self.assignment == 'hard':
            weights = np.eye(self.k)[np.argmin(distance)]
        elif self.assignment == 'support_fit':
            predictions = self.base_scores[support_items][None, :] + self.corrections[:, support_items]
            if ctx.dataset == 'movielens':
                loss = np.mean((predictions - support_labels[None, :]) ** 2, axis=1)
                # TRAIN rating variance gives temperature a fixed data-dependent scale.
                loss_scale = max(float(np.var(ctx.labels)), 1e-6)
            else:
                positive = support_labels > 0
                negative = ~positive
                if positive.any() and negative.any():
                    diff = predictions[:, positive][:, :, None] - predictions[:, negative][:, None, :]
                    scale = max(float(np.std(ctx.positive_frequency[ctx.counts > 0])), 1e-6)
                    loss = np.logaddexp(0, -diff / scale).mean(axis=(1, 2))
                else:
                    # No observed contrast: equal evidence, hence equal group weights.
                    loss = np.zeros(self.k)
                loss_scale = 1.
            weights = _softmax(-loss / (loss_scale * self.temperature))
        else:
            weights = _softmax(-distance / (self.distance_scale * self.temperature))
            if self.assignment == 'top2' and self.k > 2:
                keep = np.argsort(-weights, kind='stable')[:2]
                retained = np.zeros(self.k); retained[keep] = weights[keep]
                weights = retained / retained.sum()
        sorted_d = np.sort(distance)
        margin = float((sorted_d[1] - sorted_d[0]) / (sorted_d[1] + 1e-8)) if self.k > 1 else 0.
        return weights, float(np.min(distance)), margin

    def predict(self, support_items, support_labels, candidates):
        ctx = self.context
        support_items = np.asarray(support_items, dtype=np.int64)
        support_labels = np.asarray(support_labels, dtype=np.float64)
        candidates = np.asarray(candidates, dtype=np.int64)
        if not len(support_items) or len(support_items) != len(support_labels):
            raise ValueError('Need nonempty matching support items and labels')
        if not np.isfinite(support_labels).all():
            raise ValueError('Nonfinite support labels')
        if np.any(support_items < 0) or np.any(support_items >= ctx.num_items) or np.any(candidates < 0) or np.any(candidates >= ctx.num_items):
            raise ValueError('Unknown item ID outside fixed catalogue')
        diagnostics = {'group_entropy': 0., 'distance': 0., 'effective_evidence': 0., 'mixing_weight': 0.}
        if self.method == 'popularity':
            scores = (ctx.counts if ctx.dataset == 'movielens' else ctx.positive_counts)[candidates].copy()
        elif self.method == 'mean_rating':
            scores = ctx.raw_mean[candidates].copy()
        elif self.method == 'shrunk_mean':
            scores = self.base_scores[candidates].copy()
        elif self.method == 'bias':
            user_bias = np.sum(support_labels - ctx.global_mean - self.item_bias[support_items]) / (len(support_items) + self.bias_regularization)
            scores = ctx.global_mean + self.item_bias[candidates] + user_bias
        elif self.method == 'item_knn':
            affinity = self.similarity[candidates][:, support_items].toarray()
            if ctx.dataset == 'lastfm':
                affinity[:, support_labels <= 0] = 0
            if self.neighbors < len(support_items):
                order = np.argsort(-affinity, axis=1, kind='stable')
                discard = order[:, self.neighbors:]
                np.put_along_axis(affinity, discard, 0, axis=1)
            if ctx.dataset == 'movielens':
                residual = support_labels - ctx.raw_mean[support_items]
                correction = affinity @ residual / np.maximum(affinity.sum(axis=1), 1e-12)
                scores = self.base_scores[candidates] + correction
            else:
                # Positive item neighbours, with a small train-only popularity fallback.
                similarity_score = affinity.sum(axis=1)
                scores = similarity_score + float(self.spec.get('popularity_weight', .01)) * ctx.positive_frequency[candidates]
            diagnostics['effective_evidence'] = float((affinity > 0).sum(axis=1).mean()) if len(candidates) else 0.
        else:
            weights, distance, margin = self._weights(support_items, support_labels)
            correction = weights @ self.corrections[:, candidates]
            evidence = weights @ self.evidence[:, candidates]
            mixing = np.full(len(candidates), self.alpha)
            if self.spec.get('adaptive', False):
                # Explicit heuristic, not a posterior confidence or a proved safe rule.
                # Soft entropy is descriptive only; do not equate sharpness with truth.
                history_reliability = len(support_items) / (len(support_items) + float(self.spec.get('support_prior', 5)))
                evidence_reliability = evidence / (evidence + float(self.spec.get('evidence_prior', 5)))
                fit_reliability = 1 / (1 + distance / self.distance_scale)
                mixing *= history_reliability * evidence_reliability * fit_reliability
            scores = self.base_scores[candidates] + mixing * correction
            diagnostics = {'group_entropy': _entropy(weights), 'distance': distance,
                           'centroid_margin': margin,
                           'effective_evidence': float(evidence.mean()) if len(candidates) else 0.,
                           'mixing_weight': float(mixing.mean()) if len(candidates) else 0.,
                           'occupied_groups': int(np.sum(self.group_sizes > 0)),
                           'largest_group_fraction': float(self.group_sizes.max() / ctx.num_users)}
        scores = np.asarray(scores, dtype=np.float64)
        if not np.isfinite(scores).all():
            raise FloatingPointError('Nonfinite algorithmic prediction')
        return scores, diagnostics
