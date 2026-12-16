from datetime import datetime
from pathlib import Path
import shutil

import numpy as np

import solweig
from solweig_weather import fetch_weather
import rasterio



"""
with rasterio.open("dem.tif") as src:
    dem = src.read(1, masked=True).astype("float32").filled(np.nan)
    profile = src.profile.copy()

with rasterio.open("cdsm3.tif") as src:
    cdsm = src.read(1, masked=True).astype("float32").filled(np.nan)

tdsm = np.where(cdsm > dem, dem + (cdsm - dem) * 0.25, 0)

profile.update(dtype="float32", nodata=0, count=1)

with rasterio.open("tdsm3.tif", "w", **profile) as dst:
    dst.write(tdsm.astype("float32"), 1)
"""    




#solweig.disable_gpu()
solweig.enable_gpu()
print("GPU available:", solweig.is_gpu_available())
print("Compute backend:", solweig.get_compute_backend())
solweig.reset_gpu_metrics()


root = Path.cwd()
shutil.rmtree(root / "cache", ignore_errors=True)


surface = solweig.SurfaceData.prepare(
    dem=root / "input/dtm.tif",
    dsm=root / "input/building_dsm.tif",
    cdsm=root / "input/cdsm.tif",
    land_cover=root / "input/lulc.tif",
    working_dir=root / "cache",
    dsm_relative=False,
    cdsm_relative=True,
)


"""
surface = solweig.SurfaceData.prepare(
    dem=root / "dem.tif",
    dsm=root / "dsm.tif",
    cdsm=root / "cdsm2.tif",
    working_dir=root / "cache",
    dsm_relative=False,
    cdsm_relative=True,
 
)
"""


site = solweig.Location(
    latitude=42.09,
    longitude=-75.97,
    utc_offset=-4,
)

"""
weather = [
    solweig.Weather(
        datetime=datetime(2024, 6, 19, 15, 0),
        ta=33.7,
        rh=45,
        global_rad=750,
        ws=1.82,
    )
]
"""
weather = [
    solweig.Weather(**fetch_weather(
        datetime(2024, 6, 19, 15),
        latitude=42.09,
        longitude=-75.97,
        utc_offset=-4,
    ))
]

for w in weather:
    print(f"Date/time:       {w.datetime}")
    print(f"Air temperature: {w.ta} °C")
    print(f"Humidity:        {w.rh} %")
    print(f"Solar radiation: {w.global_rad} W/m²")
    print(f"Wind speed:      {w.ws} m/s")


result = solweig.calculate(
    surface=surface,
    location=site,
    weather=weather,
    use_anisotropic_sky=True,
    output_dir=str(root / "out"),
    outputs=["tmrt", "shadow", "utci"],
)

print(result.report())

print("GPU dispatches:", solweig.gpu_dispatch_count())
print("GPU fallbacks:", solweig.gpu_fallback_count())