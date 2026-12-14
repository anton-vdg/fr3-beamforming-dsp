import matplotlib.pyplot as plt
import numpy as np

from fr3_dsp.array_geometry import UniformPlanarArray
from fr3_dsp.beamforming import beampattern_2d, mvdr_weights
from fr3_dsp.calibration import apply_calibration, estimate_gain_phase_ls, estimate_gain_phase_mmse
from fr3_dsp.doa import music_spectrum_2d
from fr3_dsp.impairments import generate_gain_phase_mismatch, quantize_phase
from fr3_dsp.signal_model import sample_covariance, simulate_received_signal


def main():
    upa = UniformPlanarArray(nx=8, ny=8, freq_hz=10e9)

    # Zielquelle + Störer: (theta [deg], phi [deg], power)
    theta0, phi0 = 30.0, 60.0
    sources = [
        (theta0, phi0, 1.0),
        (45.0, 60.0, 100.0),
        (10.0, 20.0, 100.0),
    ]

    num_snapshots = 1000
    noise_power = 1.0

    # 1. Empfangssignal + realer Gain-/Phasen-Mismatch (unkalibriert)
    X_clean = simulate_received_signal(upa, sources, num_snapshots, noise_power, seed=42)
    g_true = generate_gain_phase_mismatch(upa.nx * upa.ny, gain_std_db=1.0, phase_std_deg=15.0, seed=42)
    X_uncal = g_true[:, None] * X_clean

    # 2. Pilot-Kalibrierung (bekannter Pilot aus Broadside 0°, 0°)
    a_pilot = upa.steering_vector(0.0, 0.0)
    X_ideal_pilot = np.outer(a_pilot, np.ones(100, dtype=complex))
    rng = np.random.default_rng(123)
    pilot_noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(X_ideal_pilot.shape) + 1j * rng.standard_normal(X_ideal_pilot.shape)
    )
    Y_pilot = g_true[:, None] * X_ideal_pilot + pilot_noise

    g_hat = estimate_gain_phase_ls(Y_pilot, X_ideal_pilot)
    #g_hat = estimate_gain_phase_mmse(Y_pilot, X_ideal_pilot, noise_power=noise_power, mismatch_var=0.08)
    X_cal = apply_calibration(X_uncal, g_hat)

    # 3. Kovarianz, MVDR (inkl. 6-Bit Phasenschieber) & MUSIC für beide Fälle
    theta_scan = np.linspace(0, 90, 91)    # 1°-Schritte
    phi_scan = np.linspace(0, 360, 181)    # 2°-Schritte
    extent = (theta_scan[0], theta_scan[-1], phi_scan[0], phi_scan[-1])

    cases = [
        ("Unkalibriert (Gain/Phase-Mismatch)", X_uncal),
        ("Kalibriert (LS-Pilot + 6-Bit Phase)", X_cal),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    for col, (title, X_case) in enumerate(cases):
        R = sample_covariance(X_case)
        w_mvdr = mvdr_weights(upa, R, theta0, phi0, diagonal_loading=1e-6)
        w_mvdr = quantize_phase(w_mvdr, num_bits=6)

        af_2d = beampattern_2d(upa, w_mvdr, theta_scan, phi_scan)
        af_2d_db = 20 * np.log10(np.maximum(af_2d, 1e-12))

        p_music = music_spectrum_2d(upa, R, len(sources), theta_scan, phi_scan)
        p_music_db = 10 * np.log10(np.maximum(p_music, 1e-12))

        # Zeile 0: MVDR Beampattern
        ax_mvdr = axes[0, col]
        im0 = ax_mvdr.imshow(
            af_2d_db.T, extent=extent, origin="lower", aspect="auto",
            cmap="viridis", vmin=-55, vmax=0,
        )
        fig.colorbar(im0, ax=ax_mvdr, label="Array Factor [dB]")
        ax_mvdr.scatter(theta0, phi0, color="red", s=50, label="Ziel")
        for idx, (t, p, _) in enumerate(sources[1:], start=1):
            ax_mvdr.scatter(t, p, color="white", marker="x", s=80, label=f"Störer {idx}")
        ax_mvdr.set_title(f"MVDR — {title}")
        ax_mvdr.set_xlabel("Zenith angle theta [deg]")
        ax_mvdr.set_ylabel("Azimuth angle phi [deg]")
        ax_mvdr.legend(loc="upper right")

        # Zeile 1: MUSIC DOA Pseudospectrum
        ax_music = axes[1, col]
        im1 = ax_music.imshow(
            p_music_db.T, extent=extent, origin="lower", aspect="auto",
            cmap="viridis",
        )
        fig.colorbar(im1, ax=ax_music, label="MUSIC Pseudospectrum [dB]")
        for t, p, _ in sources:
            ax_music.scatter(t, p, facecolors="none", edgecolors="red", s=100, linewidths=1.5)
        ax_music.set_title(f"MUSIC — {title}")
        ax_music.set_xlabel("Zenith angle theta [deg]")
        ax_music.set_ylabel("Azimuth angle phi [deg]")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
