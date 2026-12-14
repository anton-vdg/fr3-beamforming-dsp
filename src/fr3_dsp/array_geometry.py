import numpy as np

C0 = 299_792_458.0  # Lichtgeschwindigkeit [m/s]


class UniformPlanarArray:
    def __init__(self, nx: int = 8, ny: int = 8, freq_hz: float = 10e9):
        self.nx = nx
        self.ny = ny
        self.freq_hz = freq_hz
        self.wavelength = C0 / freq_hz
        self.d = self.wavelength / 2.0

        self.positions = self._build_positions()

    def _build_positions(self) -> np.ndarray:
        x = (np.arange(self.nx) - (self.nx - 1) / 2.0) * self.d
        y = (np.arange(self.ny) - (self.ny - 1) / 2.0) * self.d
        xx, yy = np.meshgrid(x, y, indexing="ij")
        zz = np.zeros_like(xx)
        return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))
    
    def steering_vector(self, theta: float, phi: float) -> np.ndarray:
        '''
        theta: Zenith (polar) angle in degrees (0° = broadside/+z, 90° = x-y plane),
        phi: Azimuth angle in degrees (0° = +x, 90° = +y),
        Returns the steering vector for the given angles.
        '''
        theta = np.deg2rad(theta)
        phi = np.deg2rad(phi)

        k = 2*np.pi / self.wavelength                                                           # Wellenzahl
        u = np.array([np.sin(theta)* np.cos(phi), np.sin(theta)* np.sin(phi), np.cos(theta)])   # Richtungsvektor

        return np.exp(1j * k * (self.positions @ u))
