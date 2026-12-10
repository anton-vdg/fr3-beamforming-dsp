import numpy as np

from array_geometry import UniformPlanarArray


def music_spectrum_2d(upa: UniformPlanarArray, R: np.ndarray, num_sources: int, thetas: np.ndarray, phis: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = np.linalg.eigh(R)
    E_n = eigvecs[:, :-num_sources]
    spectrum = np.zeros((len(thetas), len(phis)))
    for i, t in enumerate(thetas):
        for j, p in enumerate(phis):
            a = upa.steering_vector(t, p)
            spectrum[i, j] = 1 / np.sum(np.abs(E_n.conj().T @ a) ** 2)
    return spectrum

