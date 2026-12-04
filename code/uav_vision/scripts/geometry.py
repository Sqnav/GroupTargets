"""AirSim camera local forward/right/down -> world NED, all distances in metres."""
import numpy as np
from scipy.optimize import linear_sum_assignment

GEOMETRY_DIM = 12


def rotation_wxyz(quaternion):
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError('Invalid camera quaternion')
    w,x,y,z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def camera_geometry(boxes, frame, metadata):
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1,4)
    width,height = metadata['resolution']
    fov = float(metadata['reported_camera_fov_deg'])  # Actual captured intrinsics, matching recorded projected_uv.
    if width <= 0 or height <= 0 or not 0 < fov < 180:
        raise ValueError('Invalid camera intrinsics')
    focal = width / (2*np.tan(np.deg2rad(fov)/2))
    center = (boxes[:,:2]+boxes[:,2:])/2
    extent = boxes[:,2:]-boxes[:,:2]
    if not np.isfinite(boxes).all() or (extent <= 0).any():
        raise ValueError('Invalid detection boxes')
    uv = (center-np.array([width/2,height/2]))/focal
    local = np.column_stack([np.ones(len(boxes)),uv])
    local /= np.linalg.norm(local,axis=1,keepdims=True)
    camera = frame['camera']
    origin = np.asarray(camera['camera_position_ned'],dtype=np.float64)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError('Invalid camera optical center')
    direction = local @ rotation_wxyz(camera['camera_orientation_wxyz']).T
    normalized_size = extent/focal
    geometry = np.column_stack([np.log(normalized_size),
        np.log(extent[:,0]/extent[:,1]), np.log(normalized_size.prod(axis=1)), uv, local, direction])
    return geometry.astype('float32'), np.broadcast_to(origin,(len(boxes),3)).copy(), direction


def projected_depth(positions, origins, directions):
    positions,origins,directions = map(lambda a:np.asarray(a,dtype=np.float64), (positions,origins,directions))
    if not np.allclose(np.linalg.norm(directions,axis=-1),1,atol=1e-6):
        raise ValueError('Ray directions must be unit vectors')
    return np.sum((positions-origins)*directions,axis=-1)


def match_boxes(boxes, truth_xywh, threshold):
    boxes = np.asarray(boxes,dtype=float).reshape(-1,4)
    truth = np.asarray(truth_xywh,dtype=float).reshape(-1,4).copy()
    if not len(boxes) or not len(truth):return []
    truth[:,2:] += truth[:,:2]
    intersect = np.maximum(0,np.minimum(boxes[:,None,2:],truth[None,:,2:])-
                            np.maximum(boxes[:,None,:2],truth[None,:,:2])).prod(axis=2)
    union = (boxes[:,2:]-boxes[:,:2]).prod(axis=1)[:,None]+(truth[:,2:]-truth[:,:2]).prod(axis=1)[None,:]-intersect
    iou = intersect/np.maximum(union,1e-12)
    valid = iou >= threshold
    # Maximize valid match count before total IoU; one GT cannot label two boxes.
    a,b = linear_sum_assignment(np.where(valid,1-iou,min(iou.shape)+1))
    return [(int(i),int(j)) for i,j in zip(a,b) if valid[i,j]]
