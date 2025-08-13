import ctypes
import numpy as np

libbolt = ctypes.CDLL("./libbolt.so")


class Perturbations(ctypes.Structure):
    _fields_ = [
        ("delta_c", ctypes.c_double),
        ("theta_c", ctypes.c_double),
        ("delta_gamma", ctypes.c_double),
        ("theta_gamma", ctypes.c_double),
        ("Phi", ctypes.c_double),
    ]

class Cosmo(ctypes.Structure):
    _fields_ = [
        ("h", ctypes.c_double),
        ("Omega_m", ctypes.c_double),
        ("Omega_Lambda", ctypes.c_double),
        ("H0", ctypes.c_double),
        ("rho_crit", ctypes.c_double),
        ("Omega_r", ctypes.c_double),
        ("a_eq", ctypes.c_double),
    ]

    def __repr__(self):
        return "Cosmology: \n" + f"  - h = {self.h:.4f}\n" + f"  - Omega_m = {self.Omega_m:.4f}"

    def get_derived(self):
        return {
            "Omega_Lambda": self.Omega_Lambda,
            "H0": self.H0,
            "rho_crit": self.rho_crit,
            "Omega_r": self.Omega_r,
            "a_eq": self.a_eq,
        }
    
class Result(ctypes.Structure):
    _fields_ = [
        ("y", ctypes.POINTER(Perturbations)),
        ("a", ctypes.POINTER(ctypes.c_double)),
        ("timesteps", ctypes.c_int),
    ]
libbolt.InitCosmo.argtypes = [ctypes.c_double, ctypes.c_double]
libbolt.InitCosmo.restype = Cosmo
libbolt.integrate.argtypes = [Cosmo, ctypes.c_double]
libbolt.integrate.restype = Result

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    c = libbolt.InitCosmo(0.7, 0.3)
    k = 0.01
    r = libbolt.integrate(c, 0.01)
    delta_c = [r.y[i].delta_c for i in range(r.timesteps)]
    a = np.array([r.a[i] for i in range(r.timesteps)])
    plt.loglog(a, np.abs(delta_c))
    plt.show()
    # data = np.array(r.y)
    