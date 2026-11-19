from test_functions import *
from coefficients_with_layer import *
import pandas as pd


def compareIntensitiesByAngle(params, show=False):
    r = params["r"]
    l = params["l"]
    thickness = params["thickness"]
    k = params["k"]
    n_plasma = np.sqrt(1 - k ** 2)
    n_particle = params["n_particle"]
    n_medium = params["n_medium"]

    mie = CoefficientsWithLayer(n_medium, n_particle, n_plasma, l, r, r + thickness)
    thetas, SL, SR = intensity_by_angle_theta(mie, show=show)

    thetas_pymie, SL_pymie, SR_pymie = intensity_by_angle_theta_pymiescatt(
        wavelength=l,
        radius_core=r,
        m_core=n_particle,
        plasma_thickness=thickness,
        m_shell=n_plasma,
        show=show
    )

    print(np.sum((SL - SL_pymie) ** 2), np.sum(SR - SR_pymie) ** 2)





if __name__ == "__main__":
    params = {
        "r": 1.0,
        "l": 1,
        "thickness": 0.5,
        "k": 0.2,
        "n_particle": 1000 + 1000j,
        "n_medium": 1.0
    }

    # compareIntensitiesByAngle(params, show=True)

    lmbdas = np.array([0.1, 1, 10])
    plasma_layer_thickness = np.array([0.0, 0.1, 0.2, 0.3])
    w = np.array([0.2, 0.5, 0.8])

    rows = []
    for lmbda in lmbdas:
        for thickness in plasma_layer_thickness:
            for k in w:
                params["l"] = lmbda
                params["thickness"] = thickness
                params["k"] = k
                mie = CoefficientsWithLayer.from_params(params, ideal=True)
                # print(f"Длина волны: {lmbda}м\nТолщина слоя: {thickness}м\nПлазменная частота: {k} критической\nЭПР: {calculate_radar_cross_section(mie)}")
                rows.append({
                    "λ, м": lmbda,
                    "Толщина слоя, м": thickness,
                    "ω_p/ω_кр": k,
                    "ЭПР, м²": calculate_radar_cross_section(mie),
                })

    df = pd.DataFrame(rows)
    print(df)




    # lmbda = 0.55 * 1e-6
    # n_particle = 1.33 + 1j * 1e-8
    # n_layer = 1.7 + 1j * 1e-8
    # n_layer = 1
    # n_medium = 1
    # radius = 0.26 * 1e-6
    # radius_layer = radius / 100
    # radius_layer = radius + radius * 1

    # mie = Coefficients(n_medium, n_particle, lmbda, radius)
    # mie = CoefficientsWithLayer(n_medium, n_particle, n_layer, lmbda, radius, radius_layer)
    # print(mie.x_)
    # plot_intensity_by_angle_theta(mie)
    # plot_scattering_cross_section_normalized_change_radius()
    # plot_scattering_cross_section_normalized_change_lambda()
    # plot_extinction_cross_section_normalized_change_lambda()
    # plot_scattering_cross_section_normalized_change_lambda_outer_library()
    # intensity_by_angle_theta(mie)