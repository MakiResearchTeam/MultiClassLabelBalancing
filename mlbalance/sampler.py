from collections import defaultdict

import numpy as np


def labelset_to_key(labelset):
    labelset = np.asarray(labelset).reshape(-1)
    return tuple(int(x) for x in labelset.tolist())


class BalancedSampler:
    """
    Samples user-provided sample IDs according to balanced labelset probabilities.

    The sampler first chooses a labelset group according to the balanced distribution,
    then cycles through IDs inside that group so every member remains usable.
    """

    def __init__(self, sample_ids_by_group, group_probabilities, rng=None, block_size=1024, shuffle=True):
        self._sample_ids_by_group = [list(ids) for ids in sample_ids_by_group]
        self._group_probabilities = np.asarray(group_probabilities, dtype=np.float64).reshape(-1)
        self._group_probabilities = self._group_probabilities / self._group_probabilities.sum()
        self._rng = np.random.default_rng(rng)
        self._block_size = int(block_size)
        self._shuffle = bool(shuffle)

        if self._block_size <= 0:
            raise ValueError('block_size must be positive')
        if len(self._sample_ids_by_group) != len(self._group_probabilities):
            raise ValueError('sample_ids_by_group and group_probabilities must have the same length')
        if any(len(ids) == 0 for ids in self._sample_ids_by_group):
            raise ValueError('each labelset group must contain at least one sample id')

        self._group_buffers = []
        self._group_positions = []
        for ids in self._sample_ids_by_group:
            buffer_ids = list(ids)
            if self._shuffle and len(buffer_ids) > 1:
                self._rng.shuffle(buffer_ids)
            self._group_buffers.append(buffer_ids)
            self._group_positions.append(0)

        self._sample_buffer = []

    @property
    def group_probabilities(self):
        return self._group_probabilities.copy()

    def sample_id(self):
        if not self._sample_buffer:
            self._sample_buffer = self.sample_ids(self._block_size)
        return self._sample_buffer.pop()

    def sample_ids(self, num_samples):
        num_samples = int(num_samples)
        if num_samples <= 0:
            return []

        group_counts = self._allocate_group_counts(num_samples)
        sampled_ids = []
        for group_index, count in enumerate(group_counts):
            if count == 0:
                continue
            sampled_ids.extend(self._draw_from_group(group_index, count))

        if self._shuffle and len(sampled_ids) > 1:
            sampled_ids = [sampled_ids[i] for i in self._rng.permutation(len(sampled_ids))]
        return sampled_ids

    def iter_ids(self, block_size=None):
        block_size = self._block_size if block_size is None else int(block_size)
        if block_size <= 0:
            raise ValueError('block_size must be positive')

        while True:
            for sample_id in self.sample_ids(block_size):
                yield sample_id

    def empirical_group_frequencies(self, num_samples):
        num_samples = int(num_samples)
        counts = self._allocate_group_counts(num_samples)
        return counts / counts.sum()

    def _allocate_group_counts(self, num_samples):
        expected = self._group_probabilities * num_samples
        counts = np.floor(expected).astype(np.int64)
        remainder = num_samples - int(counts.sum())
        if remainder > 0:
            fractional = expected - counts
            priority = np.argsort(-(fractional + self._rng.uniform(0.0, 1e-12, size=fractional.shape[0])))
            counts[priority[:remainder]] += 1
        return counts

    def _draw_from_group(self, group_index, count):
        ids = []
        for _ in range(int(count)):
            ids.append(self._next_id_from_group(group_index))
        return ids

    def _next_id_from_group(self, group_index):
        ids = self._group_buffers[group_index]
        pos = self._group_positions[group_index]
        if pos >= len(ids):
            pos = 0
            if self._shuffle and len(ids) > 1:
                self._rng.shuffle(ids)
        sample_id = ids[pos]
        self._group_positions[group_index] = pos + 1
        return sample_id


def build_sample_groups(sample_to_labelset, expected_labelsets):
    sample_ids_by_group = defaultdict(list)
    for sample_id, labelset in sample_to_labelset.items():
        sample_ids_by_group[labelset_to_key(labelset)].append(sample_id)

    groups = []
    missing = []
    for labelset in expected_labelsets:
        key = labelset_to_key(labelset)
        ids = sample_ids_by_group.get(key, [])
        if not ids:
            missing.append(key)
        groups.append(ids)

    if missing:
        raise ValueError(
            'sample_to_labelset does not cover all balanced labelsets. Missing labelsets: '
            f'{missing}'
        )

    return groups
