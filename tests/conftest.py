import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

SIZE = 32


def write_tif(path, array, lon, lat):
    path.parent.mkdir(parents=True, exist_ok=True)
    array = array if array.ndim == 3 else array[None]
    with rasterio.open(
        path, "w", driver="GTiff", height=SIZE, width=SIZE, count=array.shape[0],
        dtype=array.dtype, crs="EPSG:4326", transform=from_origin(lon, lat, 1e-4, 1e-4),
    ) as dst:
        dst.write(array)


@pytest.fixture
def data_dir(tmp_path):
    """Two made-up tiles: one in Pakistan (dry) and one in Cambodia. Left half is water."""
    for event, chip, lon, lat in [("Pakistan", "1", 71.0, 29.0), ("Mekong", "2", 105.0, 12.0)]:
        label = np.zeros((SIZE, SIZE), "int16")
        label[:, : SIZE // 2] = 1
        label[0] = -1
        s1 = np.full((2, SIZE, SIZE), -10.0, "float32")
        s1[1, :, : SIZE // 2] = -30.0
        if event == "Pakistan":
            s1[1, SIZE // 2 :, :] = -30.0  # dark sand that looks like water
        s2 = np.full((13, SIZE, SIZE), 1000, "int16")
        write_tif(tmp_path / "S1Hand" / f"{event}_{chip}_S1Hand.tif", s1, lon, lat)
        write_tif(tmp_path / "S2Hand" / f"{event}_{chip}_S2Hand.tif", s2, lon, lat)
        write_tif(tmp_path / "LabelHand" / f"{event}_{chip}_LabelHand.tif", label, lon, lat)
    return tmp_path
