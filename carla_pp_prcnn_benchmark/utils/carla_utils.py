
import math
import numpy as np

def transform_to_matrix(transform):
    # CARLA Transform -> 4x4 matrix
    loc = transform.location
    rot = transform.rotation
    cy, sy = math.cos(math.radians(rot.yaw)), math.sin(math.radians(rot.yaw))
    cp, sp = math.cos(math.radians(rot.pitch)), math.sin(math.radians(rot.pitch))
    cr, sr = math.cos(math.radians(rot.roll)), math.sin(math.radians(rot.roll))

    # Rotation order: roll (X), pitch (Y), yaw (Z)
    R = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr           ]
    ])
    T = np.eye(4, dtype=np.float32)
    T[:3,:3] = R.astype(np.float32)
    T[:3, 3] = np.array([loc.x, loc.y, loc.z], dtype=np.float32)
    return T

def world_to_sensor(points_world, sensor_T_world):
    # points_world: Nx3, sensor_T_world: 4x4 (sensor from world)
    # need world_T_sensor = inv(sensor_T_world)
    world_T_sensor = np.linalg.inv(sensor_T_world)
    pts_h = np.concatenate([points_world, np.ones((points_world.shape[0],1), dtype=np.float32)], axis=1)
    pts = (world_T_sensor @ pts_h.T).T[:, :3]
    return pts

def carla_bbox_corners(actor):
    bb = actor.bounding_box  # center in actor frame, extents half sizes
    ex, ey, ez = bb.extent.x, bb.extent.y, bb.extent.z
    # 8 corners in actor local frame
    corners = np.array([[ ex,  ey,  ez],
                        [ ex, -ey,  ez],
                        [-ex, -ey,  ez],
                        [-ex,  ey,  ez],
                        [ ex,  ey, -ez],
                        [ ex, -ey, -ez],
                        [-ex, -ey, -ez],
                        [-ex,  ey, -ez]], dtype=np.float32)
    # shift by bbox center offset in actor frame
    corners += np.array([[bb.location.x, bb.location.y, bb.location.z]], dtype=np.float32)
    return corners

def actor_yaw_in_sensor(actor, sensor_transform_world):
    # compute yaw in sensor frame (around Z)
    import numpy as np
    T_aw = transform_to_matrix(actor.get_transform())
    T_sw = sensor_transform_world
    T_sa = np.linalg.inv(T_sw) @ T_aw
    # yaw from rotation matrix
    R = T_sa[:3,:3]
    yaw = math.atan2(R[1,0], R[0,0])  # rotation around Z in sensor frame
    return yaw

def carla_to_lidar_left_handed(pts):
    # CARLA uses x forward, y right, z up. OpenPCDet expects x forward, y left, z up.
    pts2 = pts.copy()
    pts2[:,1] = -pts2[:,1]
    return pts2

def yaw_carla_to_lidar(yaw):
    # invert sign for left-handed y
    return -yaw
