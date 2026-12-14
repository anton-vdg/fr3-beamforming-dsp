import matplotlib.pyplot as plt
import numpy as np

from fr3_dsp.array_geometry import UniformPlanarArray
from fr3_dsp.beamforming import beampattern_2d, conventional_weights, mvdr_weights
from fr3_dsp.doa import music_spectrum_2d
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

    X = simulate_received_signal(upa, sources, num_snapshots, noise_power, seed=42)
    R = sample_covariance(X)

    _w_conv = conventional_weights(upa, theta0, phi0, window="hamming")
    w_mvdr = mvdr_weights(upa, R, theta0, phi0, diagonal_loading=1e-6)

    theta_scan = np.linspace(0, 90, 91)    # 1°-Schritte
    phi_scan = np.linspace(0, 360, 181)    # 2°-Schritte

    af_2d = beampattern_2d(upa, w_mvdr, theta_scan, phi_scan)
    af_2d_db = 20 * np.log10(np.maximum(af_2d, 1e-12))

    p_music = music_spectrum_2d(upa, R, len(sources), theta_scan, phi_scan)
    p_music_db = 10 * np.log10(np.maximum(p_music, 1e-12))

    extent = (theta_scan[0], theta_scan[-1], phi_scan[0], phi_scan[-1])

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    im0 = axes[0].imshow(
        af_2d_db.T,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        vmin=-55,
        vmax=0,
    )
    fig.colorbar(im0, ax=axes[0], label="Array Factor [dB]")
    axes[0].scatter(theta0, phi0, color="red", s=50, label="Ziel")
    for idx, (t, p, _) in enumerate(sources[1:], start=1):
        axes[0].scatter(t, p, color="white", marker="x", s=80, label=f"Störer {idx}")
    axes[0].set_title("MVDR Beampattern")
    axes[0].set_xlabel("Zenith angle theta [deg]")
    axes[0].set_ylabel("Azimuth angle phi [deg]")
    axes[0].legend()

    im1 = axes[1].imshow(
        p_music_db.T,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="viridis",
    )
    fig.colorbar(im1, ax=axes[1], label="MUSIC Pseudospectrum [dB]")
    for t, p, _ in sources:
        axes[1].scatter(t, p, facecolors="none", edgecolors="red", s=100, linewidths=1.5)
    axes[1].set_title("MUSIC DOA Pseudospectrum")
    axes[1].set_xlabel("Zenith angle theta [deg]")
    axes[1].set_ylabel("Azimuth angle phi [deg]")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
