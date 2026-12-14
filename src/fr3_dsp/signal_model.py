from collections.abc import Sequence

import numpy as np

from fr3_dsp.array_geometry import UniformPlanarArray


def simulate_received_signal(
    upa: UniformPlanarArray,
    sources: Sequence[tuple[float, float, float]],
    num_snapshots: int,
    noise_power: float,
    seed: int | None = None,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    N = upa.nx * upa.ny
    X = np.zeros((N, num_snapshots), dtype=complex)
    for theta, phi, power in sources:
        a = upa.steering_vector(theta, phi)
        s = np.sqrt(power / 2) * (rng.standard_normal(num_snapshots) + 1j * rng.standard_normal(num_snapshots))
        X += np.outer(a, s)
    noise = np.sqrt(noise_power / 2) * (rng.standard_normal((N, num_snapshots)) + 1j * rng.standard_normal((N, num_snapshots)))
    return X + noise

def sample_covariance(X: np.ndarray) -> np.ndarray:
    return (X @ X.conj().T) / X.shape[1]


