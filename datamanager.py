import numpy as np


def load_lidar(file_path):
    data = np.fromfile(file_path, dtype=np.uint8)  # read raw bytes
    if data.size % 8 != 0:
        raise ValueError("File size is not divisible by 8!")

    # reshape to Nx8 bytes per point
    data = data.reshape(-1, 8)

    # extract x, y, z (uint16 little-endian)
    x = data[:, 0].astype(np.uint16) + (data[:, 1].astype(np.uint16) << 8)
    y = data[:, 2].astype(np.uint16) + (data[:, 3].astype(np.uint16) << 8)
    z = data[:, 4].astype(np.uint16) + (data[:, 5].astype(np.uint16) << 8)

    # convert to meters: scaled = int_val, so meters = int_val * 0.005 - 100
    x = x * 0.005 - 100
    y = y * 0.005 - 100
    z = z * 0.005 - 100

    # optional: intensity = data[:, 6], laser_id = data[:, 7]

    points = np.stack([x, y, z], axis=1)
    return points