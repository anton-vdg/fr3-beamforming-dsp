import numpy as np

from fr3_dsp.array_geometry import UniformPlanarArray


def conventional_weights(upa: UniformPlanarArray, theta0, phi0, window="uniform") -> np.ndarray:
    a = upa.steering_vector(theta0, phi0)
    if window == "uniform":
        return a / len(a)
    else:
        taper = window_2d(upa, window) 
        return taper * a / np.sum(taper)

def mvdr_weights(upa: UniformPlanarArray, R: np.ndarray, theta0: float, phi0: float, diagonal_loading: float = 0.0) -> np.ndarray:
    if diagonal_loading < 0:
        raise ValueError("diagonal_loading must be non-negative.")
    a = upa.steering_vector(theta0, phi0)
    R_loaded = R + diagonal_loading * np.eye(R.shape[0]) if diagonal_loading > 0 else R
    R_solve = np.linalg.solve(R_loaded, a)
    return R_solve / np.vdot(a, R_solve)

def beampattern_2d(upa: UniformPlanarArray, w: np.ndarray, thetas: np.ndarray, phis: np.ndarray) -> np.ndarray:
    results = np.zeros((len(thetas), len(phis)))
    for i, t in enumerate(thetas):
        for j, p in enumerate(phis):
            a = upa.steering_vector(t, p)
            results[i, j] = np.abs(np.vdot(w, a))
    return results

WINDOWS = {
    "uniform": np.ones,
    "hanning": np.hanning,
    "hamming": np.hamming,
    "blackman": np.blackman,
}

def window_2d(upa: UniformPlanarArray, window: str = "uniform") -> np.ndarray:
    if window not in WINDOWS:
        raise ValueError(f"Unknown window '{window}'. Available: {list(WINDOWS)}")
    fn = WINDOWS[window]
    return np.outer(fn(upa.nx), fn(upa.ny)).ravel()

