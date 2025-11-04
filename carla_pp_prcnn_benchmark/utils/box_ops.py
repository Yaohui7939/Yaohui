
import numpy as np

def corners_to_box_lidar(corners_lidar):
    # Fit oriented bbox on XY plane: compute center (mean of corners), sizes and yaw
    # For vehicles in CARLA, yaw is around Z; we infer yaw by PCA on XY
    pts = corners_lidar[:, :2]
    # PCA
    mu = pts.mean(0)
    C = np.cov((pts - mu).T)
    eigvals, eigvecs = np.linalg.eigh(C)  # ascending
    # principal direction
    main_dir = eigvecs[:, 1]  # eigenvector with largest eigenvalue
    yaw = np.arctan2(main_dir[1], main_dir[0])
    # project to axes to get lengths
    R = np.array([[np.cos(yaw), -np.sin(yaw)],
                  [np.sin(yaw),  np.cos(yaw)]], dtype=np.float32)
    proj = (pts - mu) @ R
    dx = proj[:,0].max() - proj[:,0].min()
    dy = proj[:,1].max() - proj[:,1].min()
    # z
    zmin, zmax = corners_lidar[:,2].min(), corners_lidar[:,2].max()
    dz = zmax - zmin
    cz = 0.5 * (zmin + zmax)
    center = np.array([mu[0], mu[1], cz], dtype=np.float32)
    # Ensure dx >= dy (convention: dx=length along x-forward)
    if dy > dx:
        dx, dy = dy, dx
        yaw += np.pi/2
    # Normalize yaw to [-pi, pi]
    yaw = (yaw + np.pi) % (2*np.pi) - np.pi
    return np.array([center[0], center[1], center[2], dx, dy, dz, yaw], dtype=np.float32)
