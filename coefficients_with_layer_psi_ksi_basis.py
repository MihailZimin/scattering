import numpy as np
import scipy.special


class CoefficientsWithLayerOptimized:
    def __init__(self, n_medium: complex, n_particle: complex, n_layer: complex, lmbda: float, a: float, b: float, ideal=False):
        """
        Инициализирует класс вычисления коэффициентов

        n_medium - показатель преломления среды
        n_particle - показатель преломления частицы
        lmbda - длина волны
        a - радиус частицы
        """

        self.n_medium_ = n_medium
        self.n_particle_ = n_particle
        self.n_layer_ = n_layer
        self.lambda_ = lmbda
        self.a_ = a
        self.b_ = b
        self.m1_ = n_particle / n_medium
        self.m2_ = n_layer / n_medium
        self.m_ = self.m2_ / self.m1_
        self.k_ = 2 * np.pi * n_medium / lmbda
        self.x_ = self.k_ * a
        self.y_ = self.k_ * b
        self.nmax_ = 1
        self.ideal_ = ideal

        x = max(self.x_.real, self.y_.real)
        if x <= 8:
            self.nmax_ = int(np.ceil(x + 4 * x ** (1/3) + 1))
        elif x <= 4200:
            self.nmax_ = int(np.ceil(x + 4.05 * x ** (1/3) + 2))
        else:
            self.nmax_ = int(np.ceil(x + 4 * x ** (1/3) + 2))

    @classmethod
    def from_params(cls, params, ideal=False):
        n_medium = params["n_medium"]
        n_particle = params["n_particle"]
        n_layer = np.sqrt(complex(1 - params["k"] ** 2))
        if n_layer.imag < 0:          # соглашение e^{-iwt}: Im n >= 0
            n_layer = -n_layer
        lmbda = params["l"]
        r = params["r"]
        thickness = params["thickness"]
        return CoefficientsWithLayerOptimized(n_medium, n_particle, n_layer, lmbda, r, r + thickness, ideal)

    def psi(self, z: complex):
        """
        Вычисляет все psi в диапазоне от 0 до self.nmax_
        """
    
        n_row = np.arange(0, self.nmax_ + 1)
        return z * scipy.special.spherical_jn(n_row, z)
    
    def psi_derivative(self, z: complex):
    
        n_row = np.arange(0, self.nmax_ + 1)
        return scipy.special.spherical_jn(n_row, z) + z * scipy.special.spherical_jn(n_row, z, derivative=True)
    
    def _spherical_hankel1_range(self, z: complex):
        """Сферическая функция Ханкеля 1-го рода порядка n от аргумента z."""
        n_row = np.arange(0, self.nmax_ + 1)
        return scipy.special.spherical_jn(n_row, z) + 1j * scipy.special.spherical_yn(n_row, z)
    
    def _spherical_hankel1_derivative(self, z: complex):
        n_row = np.arange(0, self.nmax_ + 1)
        return scipy.special.spherical_jn(n_row, z, derivative=True) + 1j * scipy.special.spherical_yn(n_row, z, derivative=True)
    
    def ksi(self, z: np.ndarray):
        return z * self._spherical_hankel1_range(z)
    
    def ksi_derivative(self, z: np.ndarray):
        return self._spherical_hankel1_range(z) + z * self._spherical_hankel1_derivative(z)
    
    def hi(self, z: np.ndarray):
        n_row = np.arange(0, self.nmax_ + 1)
        return -z * scipy.special.spherical_yn(n_row, z)
    
    def hi_derivative(self, z: np.ndarray):
        n_row = np.arange(0, self.nmax_ + 1)
        return -scipy.special.spherical_yn(n_row, z) - z * scipy.special.spherical_yn(n_row, z, derivative=True)
    
    def D(self, z: complex):
        n_iters = int(max(self.nmax_, abs(z))) + 16
        
        d_range = np.zeros(n_iters, dtype=complex)

        for i in range(n_iters - 2, -1, -1):
            d_range[i] = (i + 1) / z - 1 / (d_range[i + 1] + (i + 1) / z)

        return d_range[0:self.nmax_ + 1].copy()
    
    def _xi_log_derivative(self, z: complex):
        """xi_n'(z)/xi_n(z), n = 0..nmax. Прямая рекурсия (для xi она устойчива)."""
        d = np.empty(self.nmax_ + 1, dtype=complex)
        d[0] = 1j
        for k in range(1, self.nmax_ + 1):
            d[k] = 1 / (k / z - d[k - 1]) - k / z
        return d

    def get_ab(self):
        """
        Устойчивая схема в базисе (psi, xi) для слоя: f = psi + c*xi.
        Вместо 1+R (катастрофическое вычитание при большом Im z) здесь
        знаменатель Den = B + A*U, где U = T_n(z2)/T_n(z3), T_n = psi_n/xi_n,
        и U -> 0 для толстого поглощающего слоя.
        """
        x1, x2 = self.x_, self.y_
        m1, m2 = self.m1_, self.m2_
        N = self.nmax_
        n = np.arange(N + 1)

        if np.isclose(self.a_, self.b_, rtol=1e-12, atol=0):
            # слоя нет (толщина 0): обычная сфера радиуса a, схема вырождается (Den = 0/0)
            psi, ksi = self.psi(x2), self.ksi(x2)
            if self.ideal_:
                return ((self.psi_derivative(x2) / self.ksi_derivative(x2))[1:],
                        (psi / ksi)[1:])
            D = self.D(m1 * x2)
            ta, tb = D / m1 + n / x2, D * m1 + n / x2
            return ((ta[1:] * psi[1:] - psi[:-1]) / (ta[1:] * ksi[1:] - ksi[:-1]),
                    (tb[1:] * psi[1:] - psi[:-1]) / (tb[1:] * ksi[1:] - ksi[:-1]))

        z1, z2, z3 = m1 * x1, m2 * x1, m2 * x2

        D1, D2, D3 = self.D(z1), self.D(z2), self.D(z3)          # psi'/psi
        X2, X3 = self._xi_log_derivative(z2), self._xi_log_derivative(z3)  # xi'/xi

        U = np.empty(N + 1, dtype=complex)
        U[0] = np.exp(2j * (z3 - z2)) * (np.exp(2j * z2) - 1) / (np.exp(2j * z3) - 1)
        for k in range(1, N + 1):
            U[k] = U[k - 1] * ((X2[k] + k / z2) / (D2[k] + k / z2)) \
                            / ((X3[k] + k / z3) / (D3[k] + k / z3))

        psi, ksi = self.psi(x2), self.ksi(x2)
        res = []
        for mode in ("a", "b"):
            if self.ideal_:                       # идеальный проводник в ядре
                if mode == "a":                   # Y = 0
                    A, B = -D2, X2
                else:                             # Y -> inf (предел, делённый на Y)
                    A, B = np.ones_like(D2), -np.ones_like(D2)
            else:
                Y = (m2 / m1 if mode == "a" else m1 / m2) * D1
                A, B = Y - D2, X2 - Y
            den = B + A * U
            num = B * D3 + A * U * X3
            t = (num / m2 if mode == "a" else num * m2) + n / x2 * den
            res.append((t[1:] * psi[1:] - den[1:] * psi[:-1]) /
                       (t[1:] * ksi[1:] - den[1:] * ksi[:-1]))
        return res[0], res[1]

    def coefficient_a(self):
        return self.get_ab()[0]

    def coefficient_b(self):
        return self.get_ab()[1]