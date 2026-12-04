"""One relative-power figure per frame: RD and displayed AE."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates


def save_pair(path, maps, title, dynamic_range, angle_bins):
    angles = np.linspace(-90, 90, angle_bins)
    az, el = np.meshgrid(np.deg2rad(angles), np.deg2rad(angles))
    u, v = maps['u_axis'], maps['v_axis']
    coordinates = [
        (np.cos(el) * np.sin(az) - u[0]) / (u[1] - u[0]),
        (np.sin(el) - v[0]) / (v[1] - v[0]),
    ]
    angle_power = map_coordinates(maps['ae_power'], coordinates, order=1, mode='grid-wrap')
    panels = [
        (maps['rd_power'], maps['doppler_axis'], maps['range_axis'], 'RD', 'Doppler (Hz)', 'Range (m)'),
        (angle_power, angles, angles, 'AE', 'Azimuth (deg)', 'Elevation (deg)'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    try:
        for ax, (power, x, y, label, xlabel, ylabel) in zip(axes, panels):
            peak = max(float(power.max()), np.finfo(np.float32).tiny)
            db = 10 * np.log10(np.maximum(power / peak, 10**(-dynamic_range / 10)))
            dx, dy = float(x[1] - x[0]), float(y[1] - y[0])
            view = ax.imshow(db, origin='lower', aspect='auto', cmap='turbo',
                             vmin=-dynamic_range, vmax=0, interpolation='bilinear',
                             interpolation_stage='data',
                             extent=[x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2])
            ax.set(title=label, xlabel=xlabel, ylabel=ylabel)
            fig.colorbar(view, ax=ax, label='Relative power (dB)')
        fig.suptitle(title)
        fig.savefig(path, dpi=130, format='png')
    finally:
        plt.close(fig)
