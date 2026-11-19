import numpy as np
import scipy.special


class CoefficientsWithLayer:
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
        n_layer = np.sqrt(1 - params["k"] ** 2)
        lmbda = params["l"]
        r = params["r"]
        thickness = params["thickness"]
        return CoefficientsWithLayer(n_medium, n_particle, n_layer, lmbda, r, r + thickness, ideal)

    def psi(self, ro: complex):
        """
        Вычисляет все psi в диапазоне от 0 до self.nmax_
        """
    
        n_row = np.arange(0, self.nmax_ + 1)
        return ro * scipy.special.spherical_jn(n_row, ro)
    
    def psi_derivative(self, ro: complex):
    
        n_row = np.arange(0, self.nmax_ + 1)
        return scipy.special.spherical_jn(n_row, ro) + ro * scipy.special.spherical_jn(n_row, ro, derivative=True)
    
    def _spherical_hankel1_range(self, ro: complex):
        """Сферическая функция Ханкеля 1-го рода порядка n от аргумента z."""
        n_row = np.arange(0, self.nmax_ + 1)
        return scipy.special.spherical_jn(n_row, ro) + 1j * scipy.special.spherical_yn(n_row, ro)
    
    def _spherical_hankel1_derivative(self, ro: complex):
        n_row = np.arange(0, self.nmax_ + 1)
        return scipy.special.spherical_jn(n_row, ro, derivative=True) + 1j * scipy.special.spherical_yn(n_row, ro, derivative=True)
    
    def ksi(self, ro: np.ndarray):
        return ro * self._spherical_hankel1_range(ro)
    
    def ksi_derivative(self, ro: np.ndarray):
        return self._spherical_hankel1_range(ro) + ro * self._spherical_hankel1_derivative(ro)
    
    def hi(self, ro: np.ndarray):
        n_row = np.arange(0, self.nmax_ + 1)
        return -ro * scipy.special.spherical_yn(n_row, ro)
    
    def hi_derivative(self, ro: np.ndarray):
        n_row = np.arange(0, self.nmax_ + 1)
        return -scipy.special.spherical_yn(n_row, ro) - ro * scipy.special.spherical_yn(n_row, ro, derivative=True)
    
    def D(self, ro: complex):
        n_iters = int(max(self.nmax_, abs(ro))) + 16
        
        d_range = np.zeros(n_iters, dtype=complex)

        for i in range(n_iters - 2, -1, -1):
            d_range[i] = (i + 1) / ro - 1 / (d_range[i + 1] + (i + 1) / ro)

        return d_range[0:self.nmax_ + 1].copy()
    
    def A(self):
        m2x = self.x_ * self.m2_
        m1x = self.x_ * self.m1_
        psi = self.psi(m2x)
        num = self.m_ * self.D(m1x) - self.D(m2x)
        denom = self.m_ * self.D(m1x) * self.hi(m2x) - self.hi_derivative(m2x)

        return psi * num / denom
    
    def A_ideal_metal(self):
        m2x = self.x_ * self.m2_

        return self.psi_derivative(m2x) / self.hi_derivative(m2x)
    
    def B(self):
        m2x = self.x_ * self.m2_
        m1x = self.x_ * self.m1_
        psi = self.psi(m2x)
        num = self.m_ * self.D(m2x) - self.D(m1x)
        denom = self.m_ * self.hi_derivative(m2x) - self.D(m1x) * self.hi(m2x)

        return psi * num / denom
    
    def B_ideal_metal(self):
        m2x = self.x_ * self.m2_

        return self.psi(m2x) / self.hi(m2x)
    
    def D_waved(self):
        m2y = self.y_ * self.m2_
        if not self.ideal_:
            A = self.A()
        else:
            A = self.A_ideal_metal()
        
        num = self.D(m2y) - A * self.hi_derivative(m2y) / self.psi(m2y)
        denom = 1 - A * self.hi(m2y) / self.psi(m2y)
        return num / denom
    
    def G_waved(self):
        m2y = self.y_ * self.m2_
        if not self.ideal_:
            B = self.B()
        else:
            B = self.B_ideal_metal()

        num = self.D(m2y) - B * self.hi_derivative(m2y) / self.psi(m2y)
        denom = 1 - B * self.hi(m2y) / self.psi(m2y)
        return num / denom
    
    def coefficient_a(self):
        n = np.arange(1, self.nmax_ + 1)
        y = self.y_
        m2 = self.m2_

        num = (self.D_waved()[1:] / m2 + n / y) * self.psi(y)[1:] - self.psi(y)[0:-1]
        denom = (self.D_waved()[1:] / m2 + n / y) * self.ksi(y)[1:] - self.ksi(y)[0:-1]

        return num / denom
    
    def coefficient_b(self):
        n = np.arange(1, self.nmax_ + 1)
        y = self.y_
        m2 = self.m2_

        num = (self.G_waved()[1:] * m2 + n / y) * self.psi(y)[1:] - self.psi(y)[0:-1]
        denom = (self.G_waved()[1:] * m2 + n / y) * self.ksi(y)[1:] - self.ksi(y)[0:-1]

        return num / denom
    
    def get_ab(self):
        if self.ideal_ and np.isclose(self.a_, self.b_):
            y = self.y_
            a = (self.psi_derivative(y) / self.ksi_derivative(y))[1:]
            b = (self.psi(y) / self.ksi(y))[1:]
            return a, b
        
        a = self.coefficient_a()
        b = self.coefficient_b()
        return a, b
    

    