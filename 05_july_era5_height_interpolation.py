
import xarray as xr
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. DATEIPFADE
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "ERA5_Final_Data"
    / "ERA5_Madeira_Martinique_July_2006_2026.nc"
)

OUTPUT_DIR = BASE_DIR / "ERA5_Mean_Levels"
OUTPUT_DIR.mkdir(exist_ok=True)

MEAN_FILE = OUTPUT_DIR / "ERA5_mean_vertical_levels.csv"


# --------------------------------------------------
# 2. ERA5-DATEN LADEN
# --------------------------------------------------

ds = xr.open_dataset(INPUT_FILE)

# Zeitliche Mittelwerte über alle Juli-Zeitpunkte
mean_values = ds.mean(dim="time", skipna=True)

# Mittlere Höhen und Temperaturen
T2m = float(mean_values["T2m"].values)
T850 = float(mean_values["T850"].values)
T500 = float(mean_values["T500"].values)

H850 = float(mean_values["H850"].values)
H500 = float(mean_values["H500"].values)

# Mittlerer Bodendruck
SP = float(mean_values["SP"].values)

ds.close()


# --------------------------------------------------
# 3. MITTLERE AUSGANGSWERTE SPEICHERN
# --------------------------------------------------

mean_table = pd.DataFrame({
    "Level": ["Surface", "850 hPa", "500 hPa"],
    "Height_m": [2.0, H850, H500],
    "Temperature_K": [T2m, T850, T500],
    "Pressure_Pa": [SP, 85000.0, 50000.0]
})

mean_table.to_csv(MEAN_FILE, index=False)

print("\nMittlere ERA5-Ausgangswerte:")
print(mean_table.to_string(index=False))


# --------------------------------------------------
# 4. INTERPOLATIONSFUNKTION
# --------------------------------------------------

def calculate_at_height(height_m):

    if not 2 <= height_m <= 3000:
        raise ValueError(
            "Die Höhe muss zwischen 2 und 3000 m liegen."
        )

    # Höhen der drei Ausgangsniveaus
    heights = np.array([2.0, H850, H500])

    # Temperaturen in Kelvin
    temperatures = np.array([T2m, T850, T500])

    # Drücke in Pascal
    pressures = np.array([SP, 85000.0, 50000.0])

    # Prüfen, ob die Höhen aufsteigend sind
    if not np.all(np.diff(heights) > 0):
        raise ValueError(
            "Die ERA5-Höhen sind nicht aufsteigend. "
            "Bitte Ausgangsdaten prüfen."
        )

    if height_m > H500:
        raise ValueError(
            "Die eingegebene Höhe liegt oberhalb des "
            "500-hPa-Niveaus. Keine Interpolation möglich."
        )

    # Temperatur: lineare Interpolation über Höhe
    T = np.interp(
        height_m,
        heights,
        temperatures
    )

    # Druck: logarithmische Interpolation über Höhe
    log_pressure = np.interp(
        height_m,
        heights,
        np.log(pressures)
    )

    p = np.exp(log_pressure)

    # --------------------------------------------------
    # 5. DYNAMISCHE VISKOSITÄT NACH SUTHERLAND
    # --------------------------------------------------

    mu_0 = 1.716e-5       # Pa s
    T_0 = 273.15          # K
    S = 111.0             # K

    mu = (
        mu_0
        * (T / T_0) ** 1.5
        * (T_0 + S) / (T + S)
    )

    return T, p, mu


# --------------------------------------------------
# 6. HÖHE EINGEBEN UND ERGEBNIS AUSGEBEN
# --------------------------------------------------

while True:

    user_input = input(
        "\nGewünschte Höhe in Metern (2 bis 3000, "
        "oder 'q' zum Beenden): "
    )

    if user_input.lower() == "q":
        break

    try:
        height = float(user_input)

        T, p, mu = calculate_at_height(height)

        print("\nErgebnisse:")
        print("------------------------------")
        print(f"Höhe:                   {height:.1f} m")
        print(f"Temperatur:             {T:.2f} K")
        print(f"Temperatur:             {T - 273.15:.2f} °C")
        print(f"Luftdruck:              {p:.2f} Pa")
        print(f"Luftdruck:              {p / 100:.2f} hPa")
        print(f"Dynamische Viskosität:  {mu:.8e} Pa s")
        print("------------------------------")

    except ValueError as error:
        print(f"Eingabefehler: {error}")
