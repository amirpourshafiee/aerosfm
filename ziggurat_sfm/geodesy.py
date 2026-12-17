"""WGS84 (World Geodetic System 1984) conversions.

ENU means East, North, Up: a local metric frame tangent to the ellipsoid at a
reference point. All reconstruction outputs are in ENU meters.
"""
import numpy as np

A = 6378137.0                      # semi-major axis, meters
F = 1.0 / 298.257223563            # flattening
E2 = F * (2.0 - F)                 # first eccentricity squared


def geodetic_to_ecef(lat_deg, lon_deg, alt):
    """Latitude, longitude, altitude to Earth Centered Earth Fixed meters."""
    lat = np.radians(np.asarray(lat_deg, dtype=float))
    lon = np.radians(np.asarray(lon_deg, dtype=float))
    alt = np.asarray(alt, dtype=float)
    n = A / np.sqrt(1.0 - E2 * np.sin(lat) ** 2)
    x = (n + alt) * np.cos(lat) * np.cos(lon)
    y = (n + alt) * np.cos(lat) * np.sin(lon)
    z = (n * (1.0 - E2) + alt) * np.sin(lat)
    return np.stack([x, y, z], axis=-1)


def enu_rotation(lat_deg, lon_deg):
    lat, lon = np.radians(lat_deg), np.radians(lon_deg)
    return np.array([
        [-np.sin(lon), np.cos(lon), 0.0],
        [-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)],
        [np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)],
    ])


def geodetic_to_enu(lat_deg, lon_deg, alt, origin):
    """origin is (lat_deg, lon_deg, alt). Returns (..., 3) ENU meters."""
    delta = geodetic_to_ecef(lat_deg, lon_deg, alt) - geodetic_to_ecef(*origin)
    return delta @ enu_rotation(origin[0], origin[1]).T
