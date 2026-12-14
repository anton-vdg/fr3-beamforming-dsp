import numpy as np

from fr3_dsp.array_geometry import UniformPlanarArray


def music_spectrum_2d(upa: UniformPlanarArray, R: np.ndarray, num_sources: int, thetas: np.ndarray, phis: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    num_elements = R.shape[0]
    if not (1 <= num_sources < num_elements):
        raise ValueError(f"num_sources must be in [1, {num_elements - 1}], got {num_sources}.")

    eigvals, eigvecs = np.linalg.eigh(R)
    E_n = eigvecs[:, :-num_sources]
    spectrum = np.zeros((len(thetas), len(phis)))
    for i, t in enumerate(thetas):
        for j, p in enumerate(phis):
            a = upa.steering_vector(t, p)
            denom = np.sum(np.abs(E_n.conj().T @ a) ** 2)
            spectrum[i, j] = 1.0 / max(denom, eps)
    return spectrum

