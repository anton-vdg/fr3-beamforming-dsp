import numpy as np
import pytest
from fr3_dsp.array_geometry import UniformPlanarArray
from fr3_dsp.beamforming import conventional_weights, mvdr_weights
from fr3_dsp.signal_model import sample_covariance, simulate_received_signal


def test_upa_positions_shape_and_symmetry():
    upa = UniformPlanarArray(nx=8, ny=8, freq_hz=10e9)  # Arrange
    pos = upa.positions                                 # Act

    assert pos.shape == (64, 3)                         # Assert
    assert np.allclose(pos.mean(axis=0), 0.0)

def test_broadside_steering_vector():
    upa = UniformPlanarArray(nx=8, ny=8, freq_hz=10e9)
    s = upa.steering_vector(theta=0, phi=0)
    s2 = upa.steering_vector(theta=30, phi=60)

    assert s.shape == (64,)
    assert np.allclose(s, 1+0j)
    assert np.allclose(np.abs(s2), 1)


def test_conventional_distortionless():
    theta0, phi0 = 30.0, 60.0

    upa = UniformPlanarArray(nx=8, ny=8, freq_hz=10e9)
    a = upa.steering_vector(theta0, phi0)
    cw1 = conventional_weights(upa, theta0, phi0, window="uniform")
    cw2 = conventional_weights(upa, theta0, phi0, window="hamming")
    assert np.isclose(abs(np.vdot(cw1, a)), 1.0)
    assert np.isclose(abs(np.vdot(cw2, a)), 1.0)

def test_mvdr_nulls_interferer():
    theta0, phi0 = 30.0, 60.0
    sources = [
        (theta0, phi0, 1.0),
        (45.0, 60.0, 100.0),
        (10.0, 20.0, 100.0),
    ]
    num_snapshots = 1000
    noise_power = 1.0

    upa = UniformPlanarArray(nx=8, ny=8, freq_hz=10e9)
    a_target = upa.steering_vector(theta0, phi0)   
    
    for theta_i, phi_i, _ in sources[1:]:
        a_interf = upa.steering_vector(theta=theta_i, phi=phi_i)

    X = simulate_received_signal(upa, sources, num_snapshots, noise_power, seed=42)
    R = sample_covariance(X)
    w_mvdr = mvdr_weights(upa, R, theta0, phi0, diagonal_loading=1e-6)
    gain_target = abs(np.vdot(w_mvdr, a_target))
    gain_interf = abs(np.vdot(w_mvdr, a_interf))

    assert np.isclose(gain_target, 1.0)
    assert 20 * np.log10(gain_interf) < -30

