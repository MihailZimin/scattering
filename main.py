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

    mie = CoefficientsWithLayer(n_medium, n_particle, n_plasma, l, r, r + thickness, ideal=True)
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


def plasma_parameters():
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
    plasma_layer_thickness = np.array([0.1, 0.2, 0.3])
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
                    "ЭПР, м²; theta = 180": calculate_radar_cross_section(mie),
                    "ЭПР, м²; theta = 0": calculate_bistatic_rcs(mie, 0),
                    "ЭПР, м²; theta = 45": calculate_bistatic_rcs(mie, 45),
                    "ЭПР, м²; theta = 90": calculate_bistatic_rcs(mie, 90),
                    "ЭПР, м²; theta = 135": calculate_bistatic_rcs(mie, 135),
                })

    df = pd.DataFrame(rows)
    df.to_csv("results/data")
    print(df)


if __name__ == "__main__":
    params = {
        "r": 1.0,
        "l": 10,
        "thickness": 0.0,
        "k": 0.2,
        "n_particle": 1000 + 1000j,
        "n_medium": 1.0
    }

    mie = CoefficientsWithLayer.from_params(params, ideal=True)
    default_rcs = calculate_radar_cross_section(mie)
    angled_rcs = calculate_bistatic_rcs(mie, theta=180, fi=90)

    # plasma_parameters()
    # intensity_by_angle_theta(mie)

    print(np.sum((angled_rcs - default_rcs) ** 2))

    # x = np.linspace(0.5, 630, 1000)
    # lmbdas = 2 * np.pi * params["r"] / x
    x = np.logspace(-2, 1, 2000)   # от 0.01 до ~30
    lmbdas = 2 * np.pi * params["r"] / x
    # lmbdas = np.linspace(0.01, 10, 10000)
    plot_extinction_cross_section_normalized_change_lambda_plasma(params, lmbdas, normalized=False)

    # compareIntensitiesByAngle(params, show=True)
    # plasma_parameters()


    # plot_scattering_cross_section_normalized_change_radius()
    # plot_scattering_cross_section_normalized_change_lambda()
    # plot_extinction_cross_section_normalized_change_lambda()
    # plot_scattering_cross_section_normalized_change_lambda_outer_library()