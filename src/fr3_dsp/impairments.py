import numpy as np

from fr3_dsp.array_geometry import UniformPlanarArray


def quantize_phase(w: np.ndarray, num_bits: int) -> np.ndarray:
    if num_bits < 1:
        raise ValueError(f"num_bits must be >= 1, got {num_bits}.")
    w_abs = np.abs(w)
    w_phase = np.angle(w)
    step = 2 * np.pi / (2**num_bits)
    quant_phase = np.round(w_phase / step) * step
    return w_abs * np.exp(1j * quant_phase)


def generate_gain_phase_mismatch(num_elements: int, gain_std_db: float, phase_std_deg: float, seed: int | None = None) -> np.ndarray:
    if num_elements < 1:
        raise ValueError(f"num_elements must be >= 1, got {num_elements}.")
    if gain_std_db < 0 or phase_std_deg < 0:
        raise ValueError("Standard deviations must be non-negative.")

    rng = np.random.default_rng(seed)
    gain_db = rng.normal(0.0, gain_std_db, size=num_elements)
    gain_lin = 10.0 ** (gain_db / 20.0)
    phase_rad = np.deg2rad(rng.normal(0.0, phase_std_deg, size=num_elements))
    return gain_lin * np.exp(1j * phase_rad)


def generate_mutual_coupling_matrix(upa: UniformPlanarArray, coupling_coeff: complex = 0.15, decay: float = 1.0) -> np.ndarray:
    D = np.linalg.norm(upa.positions[:, None, :] - upa.positions[None, :, :], axis=-1)
    C = coupling_coeff * np.exp(-decay * (D / upa.d - 1.0))
    np.fill_diagonal(C, 1.0)
    return C
