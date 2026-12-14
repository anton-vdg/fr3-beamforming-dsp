import numpy as np


def estimate_gain_phase_ls(Y: np.ndarray, X_ideal: np.ndarray) -> np.ndarray:
    """Least-Squares (LS) Schätzung des komplexen Gain-/Phasen-Mismatch pro Element.

    Y:       Gemessenes Pilot-Signal, Shape (N, L)
    X_ideal: Bekanntes ideales Pilot-Signal, Shape (N, L)
    Returns: Geschätzter komplexer Faktor g_hat, Shape (N,)
    """
    if Y.shape != X_ideal.shape:
        raise ValueError(f"Shape mismatch: Y {Y.shape} vs. X_ideal {X_ideal.shape}.")

    energy = np.sum(np.abs(X_ideal) ** 2, axis=1)
    if np.any(energy == 0):
        raise ValueError("X_ideal has zero energy on at least one element.")

    return np.sum(Y * np.conj(X_ideal), axis=1) / energy


def estimate_gain_phase_mmse(
    Y: np.ndarray,
    X_ideal: np.ndarray,
    noise_power: float,
    mismatch_var: float,
) -> np.ndarray:
    """Linear MMSE-Schätzung des komplexen Gain-/Phasen-Mismatch um den Nominalwert 1.0.

    Y:            Gemessenes Pilot-Signal, Shape (N, L)
    X_ideal:      Bekanntes ideales Pilot-Signal, Shape (N, L)
    noise_power:  Rauschvarianz pro Element und Snapshot (>= 0)
    mismatch_var: Erwartete Varianz der Abweichung (g - 1) (>= 0)
    Returns:      Geschätzter komplexer Faktor g_hat, Shape (N,)
    """
    if Y.shape != X_ideal.shape:
        raise ValueError(f"Shape mismatch: Y {Y.shape} vs. X_ideal {X_ideal.shape}.")
    if noise_power < 0 or mismatch_var < 0:
        raise ValueError("noise_power and mismatch_var must be non-negative.")

    energy = np.sum(np.abs(X_ideal) ** 2, axis=1)
    denom = mismatch_var * energy + noise_power
    if np.any(denom == 0):
        raise ValueError("Denominator is zero; check X_ideal, noise_power, and mismatch_var.")

    residual_corr = np.sum((Y - X_ideal) * np.conj(X_ideal), axis=1)
    return 1.0 + (mismatch_var * residual_corr) / denom


def apply_calibration(X: np.ndarray, g_hat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Wendet komplexe Kalibrierungsgewichte (1 / g_hat) auf Empfangsdaten X (N, L) an."""
    if X.shape[0] != g_hat.shape[0]:
        raise ValueError(f"Element count mismatch: X has {X.shape[0]}, g_hat has {g_hat.shape[0]}.")
    if np.any(np.abs(g_hat) < eps):
        raise ValueError("g_hat contains near-zero entries; cannot invert safely.")

    cal_weights = 1.0 / g_hat
    return cal_weights[:, None] * X
