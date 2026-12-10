#!/usr/bin/env python3
"""Capture discrete pose transitions using each plan's frozen motion policy."""
from __future__ import annotations
import argparse, hashlib, json, math, socket, time, traceback
from pathlib import Path
import numpy as np
import cv2
import airsim
from scipy.spatial.transform import Rotation
from depth_io import DEPTH_METADATA, write_depth_png
from segmentation_palette import SEGMENTATION_IDS, SEGMENTATION_COLORS_RGB
from segmentation_instances import InstanceExtractor
from plan_validation import (validate_plan, validate_observer_constraints,validate_observer_detectability_geometry,
    motion_parameters,is_unoccluded_approach,is_expert_follow,quaternion_distance_deg,validate_station_sampling_geometry)
from uav_appearance import load_appearance, apply_appearance
from uav_assets import resolve_asset_ids,reference_from_metadata,actor_positions_for_reference
from runtime_paths import settings_path,require_batch_path
from map_boundary import validate_points_ned
from formation_spacing import validate_nearest_neighbours
from plan_preview_paths import is_preview_only_output
from tqdm import tqdm
from msgpackrpc.error import TimeoutError as RPCTimeoutError, TransportError

RPC_FAILURES = (RPCTimeoutError, TransportError, OSError)
# Initialize segmentation before depth: the packaged Vulkan renderer crashes
# when segmentation is first requested after RGB/depth at this resolution.
DEFAULT_WARMUP_ORDER = ("segmentation", "rgb", "depth")
RGB_ONLY_WARMUP_ORDER = ("segmentation", "rgb")


class RenderQualityRejection(RuntimeError):
    """A rendered candidate is unsuitable; infrastructure errors use other types."""
    def __init__(self, diagnostics):
        self.diagnostics=diagnostics
        super().__init__('Rendered frame quality rejected: '+json.dumps(diagnostics,separators=(',',':')))

PALETTE = SEGMENTATION_COLORS_RGB
def xyz(p): return np.array([p.x_val,p.y_val,p.z_val],dtype=float)
def qwxyz(q): return np.array([q.w_val,q.x_val,q.y_val,q.z_val],dtype=float)
def rotation(q): return Rotation.from_quat([q[1],q[2],q[3],q[0]]).as_matrix()
def yaw_of(q): return math.atan2(2*(q[0]*q[3]+q[1]*q[2]),1-2*(q[2]**2+q[3]**2))
def wrap(a): return math.atan2(math.sin(a),math.cos(a))
def pose(pos,yaw,orientation_wxyz=None):
    if orientation_wxyz is None:
        orientation=airsim.to_quaternion(0,0,float(yaw))
    else:
        q=np.asarray(orientation_wxyz,float);quaternion_distance_deg(q,q);q=q/np.linalg.norm(q)
        orientation=airsim.Quaternionr(float(q[1]),float(q[2]),float(q[3]),float(q[0]))
    return airsim.Pose(airsim.Vector3r(*map(float,pos)),orientation)
def jwrite(path,value): path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding="utf-8")

def projection_check(targets,cam,width,height,hfov,margin):
    origin=np.asarray(cam["camera_position_ned"],dtype=float)
    local=np.einsum("ij,nj->ni",rotation(cam["camera_orientation_wxyz"]).T,np.asarray(targets)-origin,optimize=False)
    focal=width/(2*math.tan(math.radians(hfov)/2))
    uv=[];all_inside=True
    for forward,right,down in local:
        if not np.isfinite([forward,right,down]).all() or forward<=0:
            uv.append(None);all_inside=False;continue
        u=width/2+focal*right/forward;v=height/2+focal*down/forward
        uv.append([float(u),float(v)])
        all_inside=all_inside and margin<=u<=width-margin and margin<=v<=height-margin
    return uv,bool(all_inside)

class Collector:
    def __init__(self,port,vehicle="Drone_1",image_rpc_mode="serial",render_max_fps=120.,capture_depth=True):
        if image_rpc_mode not in ("serial","paired"):
            raise ValueError("image_rpc_mode must be serial or paired")
        self.image_rpc_mode=image_rpc_mode
        if type(capture_depth) is not bool:raise ValueError('capture_depth must be an explicit boolean')
        self.capture_depth=capture_depth
        self.render_max_fps=float(render_max_fps)
        if not math.isfinite(self.render_max_fps) or not 1<=self.render_max_fps<=120:
            raise ValueError("render_max_fps must be finite and between 1 and 120")
        self._rpc_samples={};self._capture_profile_phase="setup"
        self.appearance_profile=load_appearance(verify_runtime=True)
        if self.appearance_profile.get('enabled'):
            project_settings=json.loads(settings_path().read_text())
            if port!=project_settings['ApiServerPort']:
                raise ValueError('Color-patched assets require the project-owned City10 RPC endpoint')
        self.c=airsim.MultirotorClient(ip="127.0.0.1",port=port,timeout_value=60)
        self.c.confirmConnection()
        self.configure_rpc_nodelay(True)
        self.instrument_rpc()
        settings=json.loads(self.c.getSettingsString())
        if settings.get("PhysicsEngineName")!="ExternalPhysicsEngine":
            raise RuntimeError("Restart City10 with the updated ExternalPhysicsEngine settings; velocity physics is not accepted")
        if settings.get("ClockType")!="SteppableClock":
            raise RuntimeError("Use the updated SteppableClock settings for paused capture")
        self.vehicle=vehicle;self.names=[];self.target_reference=None
        self.reported_fov=float(self.c.simGetCameraInfo("0",vehicle_name=vehicle).fov)
        captures=settings.get("Vehicles",{}).get(vehicle,{}).get("Cameras",{}).get("0",{}).get("CaptureSettings",
            settings.get("CameraDefaults",{}).get("CaptureSettings",[]))
        required_types={0,2,5} if self.capture_depth else {0,5}
        sizes=[(int(x["Width"]),int(x["Height"])) for x in captures if int(x["ImageType"]) in required_types]
        if (not required_types<={int(x['ImageType']) for x in captures} or len(set(sizes))!=1):
            raise RuntimeError("Requested image modalities must use one explicit image resolution")
        self.resolution=list(sizes[0])
        self.capture_render_settings=dict(camera_capture_settings=captures,
            camera_defaults=settings.get('CameraDefaults',{}),time_of_day=settings.get('TimeOfDay',{}),
            frame_clock='one second per dataset transition; render clock is synchronization only')
    def instrument_rpc(self):
        """Measure synchronous calls, including failed waits, without retries.

        Async target-pose requests are excluded; these totals are not a complete
        frame breakdown. No timing value changes capture acceptance or motion.
        """
        original=self.c.client.call
        def measured(method,*args):
            key=method
            if method=="simGetImages" and args:
                key+=":"+",".join(str(int(r.image_type)) for r in args[0])
            phase=self._capture_profile_phase
            start=time.perf_counter();failed=True
            try:
                result=original(method,*args);failed=False;return result
            finally:
                self._rpc_samples.setdefault((phase,key),[]).append((time.perf_counter()-start,failed))
        self.c.client.call=measured
    def rpc_timing_summary(self):
        phases={}
        for (phase,key),samples in self._rpc_samples.items():
            values=sorted(t for t,_ in samples);n=len(values)
            phases.setdefault(phase,{})[key]=dict(calls=n,failed_calls=sum(f for _,f in samples),
                total_seconds=sum(values),max_seconds=values[-1],p50_seconds=values[(n-1)//2],
                p95_seconds=values[int((n-1)*.95)],over_500ms=sum(t>.5 for t in values),
                over_1s=sum(t>1. for t in values))
        return dict(version=1,clock="time.perf_counter",phases=phases,
            scope="Synchronous RPC calls only, including failures; async target poses and image encoding excluded")
    def configure_rpc_nodelay(self,enabled):
        """Set and verify TCP_NODELAY on this collector's connected sockets."""
        rpc=self.c.client
        if rpc._request_table:
            raise RuntimeError("Change TCP_NODELAY only between completed RPC groups")
        sockets=rpc._transport._sockets
        if not sockets:raise RuntimeError("No connected RPC socket for TCP_NODELAY")
        states=[]
        for connection in sockets:
            stream=connection._stream
            before=int(stream.socket.getsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY))
            stream.set_nodelay(bool(enabled))
            after=int(stream.socket.getsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY))
            if after!=int(bool(enabled)):raise RuntimeError("TCP_NODELAY was not applied")
            states.append(dict(fd=stream.socket.fileno(),before=before,after=after))
        self.rpc_tcp_nodelay=bool(enabled)
        return states
    def advance(self,render_ticks):
        # These are engine-render updates, not dataset movement steps.
        if isinstance(render_ticks,bool) or int(render_ticks)!=render_ticks or render_ticks<1:
            raise ValueError("render_ticks must be a positive integer")
        before=int(self.c.getMultirotorState(vehicle_name=self.vehicle).timestamp)
        self.c.simContinueForFrames(int(render_ticks))
        deadline=time.monotonic()+30
        while True:
            paused=self.c.simIsPause()
            after=int(self.c.getMultirotorState(vehicle_name=self.vehicle).timestamp)
            if paused and after>before:
                self.verify_observer_pose()
                return
            if time.monotonic()>deadline:raise RuntimeError("Engine render ticks did not finish")
            time.sleep(.002)
    def state(self):
        timestamp=int(self.c.getMultirotorState(vehicle_name=self.vehicle).timestamp)
        p=self.c.simGetVehiclePose(vehicle_name=self.vehicle);q=qwxyz(p.orientation)
        return dict(position_ned=xyz(p.position).tolist(),orientation_wxyz=q.tolist(),
                    yaw_deg=math.degrees(yaw_of(q)),timestamp_ns=timestamp)
    def set_observer(self,position,yaw,orientation_wxyz=None):
        # Multirotor setPose queues an Actor update. While paused, getPose can
        # still return the previous rendered pose until engine ticks finish.
        position=np.asarray(position,dtype=float)
        if position.shape!=(3,) or not np.isfinite(position).all() or not math.isfinite(yaw):
            raise ValueError("Observer pose must contain finite position and yaw")
        commanded=pose(position,yaw,orientation_wxyz)
        quaternion=qwxyz(commanded.orientation)
        if abs(math.degrees(wrap(yaw_of(quaternion)-yaw)))>1e-5:
            raise ValueError('Observer yaw differs from the full commanded attitude')
        self.c.simSetVehiclePose(commanded,ignore_collision=True,vehicle_name=self.vehicle)
        self._requested_observer_pose=(position.copy(),float(yaw),quaternion)
    def verify_observer_pose(self):
        state=self.state()
        requested=getattr(self,"_requested_observer_pose",None)
        if requested is None:return state
        position,yaw,quaternion=requested
        actual=np.asarray(state["position_ned"],dtype=float)
        error=float(np.linalg.norm(actual-position))
        yaw_error=abs(math.degrees(wrap(math.radians(state["yaw_deg"])-yaw)))
        attitude_error=quaternion_distance_deg(state['orientation_wxyz'],quaternion)
        if not np.isfinite(actual).all() or not math.isfinite(yaw_error) or error>.02 or yaw_error>.05 or attitude_error>.05:
            detail=dict(requested_position_ned=position.tolist(),
                actual_position_ned=actual.tolist(),position_error_m=error,
                requested_yaw_deg=math.degrees(yaw),actual_yaw_deg=state["yaw_deg"],
                yaw_error_deg=yaw_error,attitude_error_deg=attitude_error,
                requested_orientation_wxyz=quaternion.tolist(),position_tolerance_m=.02,yaw_tolerance_deg=.05)
            raise RuntimeError("Observer pose mismatch after engine render ticks: "+json.dumps(detail))
        return state
    def place_group(self,positions,yaw):
        requested=actor_positions_for_reference(positions,getattr(self,'target_reference',None),yaw)
        jobs=[self.c.client.call_async("simSetObjectPose",name,pose(p,yaw),True)
              for name,p in zip(self.names,requested)]
        for job in jobs:job.get()
        return self._read_group_reference_positions(positions)
    def _read_group_reference_positions(self,positions):
        jobs=[self.c.client.call_async("simGetObjectPose",name) for name in self.names]
        actual=[];origins=[];orientations=[]
        reference=getattr(self,'target_reference',None)
        offset=(np.asarray(reference['center_local_ue_m_at_scale_1'])*np.array([1.,1.,-1.])*reference['scale']
                if reference is not None else np.zeros(3))
        for name,p,job in zip(self.names,positions,jobs):
            measured=airsim.Pose.from_msgpack(job.get())
            origin=xyz(measured.position);q=qwxyz(measured.orientation)
            got=origin+rotation(q)@offset if reference is not None else origin
            if not np.isfinite(got).all() or np.linalg.norm(got-p)>.02:
                raise RuntimeError("Target pose mismatch: "+name)
            origins.append(origin.tolist());orientations.append(q.tolist())
            actual.append(got.tolist())
        self._group_actor_origins=origins;self._group_orientations=orientations
        return actual
    def read_images_serial(self,requests):
        # Keep readbacks separate and record the exact request being made;
        # the packaged engine can still crash even with one request per RPC.
        if not self.c.simIsPause():
            raise RuntimeError("Serial image capture requires a paused simulator")
        responses=[]
        for request in requests:
            modality={0:"rgb",2:"depth",5:"segmentation"}.get(int(request.image_type),str(request.image_type))
            context=getattr(self,"_image_context","capture")
            self.last_image_request=dict(context=context,modality=modality,status="requesting",
                                         request_index=getattr(self,"_image_request_count",0)+1)
            self._image_request_count=self.last_image_request["request_index"]
            verbose=context.startswith("warmup")
            if verbose:print(json.dumps(dict(event="image_rpc_start",**self.last_image_request)),flush=True)
            try:
                batch=self.c.simGetImages([request],vehicle_name=self.vehicle)
            except Exception as exc:
                if isinstance(exc,RPC_FAILURES):self._rpc_unresponsive=True
                self.last_image_request.update(status="failed",error=str(exc))
                print(json.dumps(dict(event="image_rpc_failed",**self.last_image_request)),flush=True)
                raise RuntimeError(f"Image RPC failed during {context}, modality={modality}: {exc}") from exc
            if len(batch)!=1:
                raise RuntimeError("Expected exactly one image response per modality")
            responses.append(batch[0])
            self.last_image_request["status"]="returned"
            if verbose:print(json.dumps(dict(event="image_rpc_returned",**self.last_image_request)),flush=True)
        return responses
    def validate_batched_responses(self,requests,responses):
        """Reject partial, reordered, or misaligned modality results before use."""
        if len(responses)!=len(requests):
            raise RuntimeError("Batched image response count does not match requests")
        expected_size=tuple(getattr(self,"resolution",(responses[0].width,responses[0].height)))
        for request,response in zip(requests,responses):
            modality={0:"rgb",2:"depth",5:"segmentation"}.get(int(request.image_type),str(request.image_type))
            if int(response.image_type)!=int(request.image_type):
                raise RuntimeError(f"Batched image response type mismatch for {modality}")
            width,height=int(response.width),int(response.height)
            if width<=0 or height<=0 or (width,height)!=expected_size:
                raise RuntimeError(f"Batched image response size mismatch for {modality}")
            if bool(response.pixels_as_float)!=bool(request.pixels_as_float) or bool(response.compress):
                raise RuntimeError(f"Batched image response encoding mismatch for {modality}")
            size=len(response.image_data_float) if request.pixels_as_float else len(response.image_data_uint8)
            expected=width*height*(1 if request.pixels_as_float else 3)
            if size!=expected:
                raise RuntimeError(f"Batched image response buffer mismatch for {modality}")
        stamps=[int(response.time_stamp) for response in responses]
        if min(stamps)<=0 or len(set(stamps))!=1:
            raise RuntimeError("Batched image timestamps are not aligned in the paused simulator")
        positions=np.asarray([xyz(response.camera_position) for response in responses])
        quaternions=np.asarray([qwxyz(response.camera_orientation) for response in responses])
        norms=np.linalg.norm(quaternions,axis=1)
        if not np.isfinite(positions).all() or not np.isfinite(quaternions).all() or np.any(norms<1e-9):
            raise RuntimeError("Batched image camera pose is nonfinite or invalid")
        quaternions=quaternions/norms[:,None]
        if (np.max(np.linalg.norm(positions-positions[0],axis=1))>1e-4 or
                np.any(np.abs(quaternions@quaternions[0])<1.-1e-8)):
            raise RuntimeError("Batched image camera poses are not aligned")
    def read_images_batched(self,requests):
        """Read one batch; production uses only the RGB/segmentation color pair.

        Full RGB/depth/segmentation batches remain diagnostic-only because they
        reproduced a native Vulkan crash after movement. Never retry a dead RPC.
        """
        if not self.c.simIsPause():
            raise RuntimeError("Batched image capture requires a paused simulator")
        context=getattr(self,"_image_context","capture")
        modalities=[{0:"rgb",2:"depth",5:"segmentation"}.get(int(r.image_type),str(r.image_type)) for r in requests]
        self.last_image_request=dict(context=context,modality="batched",modalities=modalities,
            status="requesting",request_index=getattr(self,"_image_request_count",0)+1)
        self._image_request_count=self.last_image_request["request_index"]
        try:
            responses=self.c.simGetImages(requests,vehicle_name=self.vehicle)
            self.validate_batched_responses(requests,responses)
        except Exception as exc:
            if isinstance(exc,RPC_FAILURES):self._rpc_unresponsive=True
            self.last_image_request.update(status="failed",error=str(exc))
            print(json.dumps(dict(event="image_rpc_failed",**self.last_image_request)),flush=True)
            raise RuntimeError(f"Batched image RPC failed during {context}, modalities={','.join(modalities)}: {exc}") from exc
        self.last_image_request["status"]="returned"
        return responses
    def read_images_paired(self,requests):
        """Bundle RGB and segmentation; keep floating-point depth in its own RPC."""
        if [int(request.image_type) for request in requests]==[0,5]:
            return self.read_images_batched(requests)
        if [int(request.image_type) for request in requests]!=[0,2,5]:
            raise ValueError("Paired capture requires canonical RGB/depth/segmentation requests")
        colors=self.read_images_batched([requests[0],requests[2]])
        depth=self.read_images_serial([requests[1]])
        responses=[colors[0],depth[0],colors[1]]
        try:
            self.validate_batched_responses(requests,responses)
        except Exception as exc:
            self.last_image_request.update(status="failed",modality="paired",error=str(exc))
            print(json.dumps(dict(event="image_rpc_failed",**self.last_image_request)),flush=True)
            raise RuntimeError(f"Paired image response validation failed during {getattr(self,'_image_context','capture')}: {exc}") from exc
        return responses
    def verify_group_positions(self,positions):
        # During settling, physics-disabled actors should not move. Retain each
        # real readback check while avoiding identical repeated pose writes.
        return self._read_group_reference_positions(positions)
    def prepare(self,first,episode_id,assets,scale,*,warmup_images=True,warmup_order=None):
        required=DEFAULT_WARMUP_ORDER if getattr(self,'capture_depth',True) else RGB_ONLY_WARMUP_ORDER
        order=required if warmup_order is None else tuple(warmup_order)
        if len(order)!=len(required) or set(order)!=set(required):
            raise ValueError('warmup_order must contain exactly the requested image modalities')
        self.c.simPause(True);self.c.reset();self.c.simPause(True)
        # Finish the deferred reset before placing the first dataset pose.
        # These engine updates produce no observations or movement actions.
        self._requested_observer_pose=None
        self.advance(3)
        # Startup -ExecCmds is deferred until the first engine ticks. Setting
        # this in __init__ races with the launcher's initial t.MaxFPS command.
        if not self.c.simRunConsoleCommand(f"t.MaxFPS {self.render_max_fps:g}"):
            raise RuntimeError("Unreal rejected the capture render-rate cap")
        self.set_observer(first["observer_reference_ned"],first["observer_yaw_rad"],first.get('observer_orientation_wxyz'))
        self.c.simSetSegmentationObjectID(".*",-1,True)
        target_yaw=first.get("target_yaw_rad",first["observer_yaw_rad"])
        actor_positions=actor_positions_for_reference(first["group_positions_ned"],getattr(self,'target_reference',None),target_yaw)
        for i,p in enumerate(actor_positions):
            name=f"CGT_{episode_id}_member_{i:02d}"
            spawned=self.c.simSpawnObject(name,assets[i%len(assets)],pose(p,target_yaw),
                airsim.Vector3r(scale,scale,scale),physics_enabled=False,is_blueprint=False)
            if not spawned:raise RuntimeError("Spawn failed: "+name)
            self.names.append(str(spawned))
            apply_appearance(self.c,str(spawned),assets[i%len(assets)],getattr(self,'appearance_profile',{'enabled':False}))
            if not self.c.simSetSegmentationObjectID(str(spawned),SEGMENTATION_IDS[i],False):
                if not self.c.simSetSegmentationObjectID(".*"+str(spawned)+".*",SEGMENTATION_IDS[i],True):
                    raise RuntimeError("Segmentation assignment failed: "+str(spawned))
        self.place_group(first["group_positions_ned"],target_yaw)
        self.set_observer(first["observer_reference_ned"],first["observer_yaw_rad"],first.get('observer_orientation_wxyz'))
        for settle_index in range(12):
            if settle_index:
                self.verify_group_positions(first["group_positions_ned"])
            self.advance(3)
        if warmup_images:
            # Complete all pose/asset initialization before enabling cameras,
            # then prime each render target separately before any saved frame.
            image_types=dict(rgb=airsim.ImageType.Scene,depth=airsim.ImageType.DepthPerspective,
                             segmentation=airsim.ImageType.Segmentation)
            for warmup_index in range(3):
                self.advance(3)
                self._image_context=f"warmup {warmup_index+1}/3"
                self.read_images_serial([airsim.ImageRequest("0",image_types[name],name=="depth",False)
                                         for name in order])
            self._image_context="capture"
        state=self.state()
        if np.linalg.norm(np.asarray(state["position_ned"])-first["observer_reference_ned"])>.02:
            raise RuntimeError("External-physics observer drifted during warmup")
        self.collision_baseline=int(self.c.simGetCollisionInfo(vehicle_name=self.vehicle).time_stamp)
    def capture(self):
        self._image_context=getattr(self,"capture_context","capture")
        before=self.verify_observer_pose()
        mode=getattr(self,"image_rpc_mode","serial")
        read_images={"serial":self.read_images_serial,"paired":self.read_images_paired}[mode]
        capture_depth=getattr(self,'capture_depth',True)
        requests=[airsim.ImageRequest("0",airsim.ImageType.Scene,False,False)]
        if capture_depth:requests.append(airsim.ImageRequest("0",airsim.ImageType.DepthPerspective,True,False))
        requests.append(airsim.ImageRequest("0",airsim.ImageType.Segmentation,False,False))
        responses=read_images(requests)
        if not capture_depth:self.validate_batched_responses(requests,responses)
        after=self.state()
        if np.linalg.norm(np.asarray(after["position_ned"])-before["position_ned"])>1e-4:
            raise RuntimeError("Observer moved during paused capture")
        r,s=responses[0],responses[-1];d=responses[1] if capture_depth else None
        if not r.image_data_uint8 or (capture_depth and len(d.image_data_float)!=r.width*r.height):
            raise RuntimeError("Empty or mismatched image response")
        bgr=np.frombuffer(r.image_data_uint8,dtype=np.uint8).reshape(r.height,r.width,3).copy()
        depth=np.asarray(d.image_data_float,dtype=np.float32).reshape(d.height,d.width) if capture_depth else None
        seg=np.frombuffer(s.image_data_uint8,dtype=np.uint8).reshape(s.height,s.width,3)[:,:,::-1]
        colors=tuple(tuple(color) for color in PALETTE[:len(self.names)])
        if getattr(self,"_segmentation_colors",None)!=colors:
            self._segmentation_extractor=InstanceExtractor(colors)
            self._segmentation_colors=colors
        pixels,boxes=self._segmentation_extractor.extract(seg)
        # Kept only in memory for exact instance-vs-background measurements.
        # No segmentation or depth output is added by the render quality gate.
        self._last_segmentation_rgb=seg
        stamps=[int(x.time_stamp) for x in responses]
        camera=dict(capture_protocol=f"{mode}_rpc_paused_pose",rgb_timestamp_ns=stamps[0],segmentation_timestamp_ns=stamps[-1],
            render_timestamp_skew_ns=max(stamps)-min(stamps),camera_position_ned=xyz(r.camera_position).tolist(),
            camera_orientation_wxyz=qwxyz(r.camera_orientation).tolist())
        if capture_depth:camera['depth_timestamp_ns']=stamps[1]
        return before,bgr,depth,pixels,boxes,camera
    def checked_capture(self,targets,tracking,margin,min_pixels,min_bbox=2):
        last_error=""
        quality_failure=None
        for _ in range(5):
            result=self.capture()
            quality_failure=None
            state,bgr,depth,pixels,boxes,cam=result
            self._last_render_bgr=bgr
            expected=np.asarray(state["position_ned"])+rotation(state["orientation_wxyz"])@np.array([.46,0,0])
            if np.linalg.norm(np.asarray(cam["camera_position_ned"])-expected)>.03:
                last_error="Camera pose does not yet match teleported observer";continue
            q1=np.asarray(cam["camera_orientation_wxyz"]);q2=np.asarray(state["orientation_wxyz"])
            if abs(float(np.dot(q1/np.linalg.norm(q1),q2/np.linalg.norm(q2))))<math.cos(math.radians(.1)/2):
                last_error="Camera orientation does not yet match observer";continue
            uv,in_fov=projection_check(targets,cam,bgr.shape[1],bgr.shape[0],self.reported_fov,margin)
            visible=len(pixels)==len(targets) and all(p>=min_pixels for p in pixels)
            boxes_inside=len(boxes)==len(targets) and all(box is not None and box[2]>=min_bbox and box[3]>=min_bbox and box[0]>=margin and box[1]>=margin and
                             box[0]+box[2]<=bgr.shape[1]-margin and box[1]+box[3]<=bgr.shape[0]-margin
                             for box in boxes)
            if tracking and not(in_fov and visible and boxes_inside):
                last_error="Required clear frame has missing/small target boxes or violates the image margin"
                quality_failure=dict(reason='actual_visibility_or_bbox',message=last_error,pixels=pixels,boxes_xywh=boxes)
                continue
            policy=getattr(self,'visibility_policy',None)
            if policy is not None:
                from group_visibility import evaluate_group_visibility
                if any(max(box[2:])<policy['min_bbox_long_side_px'] or box[2]*box[3]<policy['min_bbox_area_px'] for box in boxes):
                    last_error='Actual segmentation bbox fails the joint long-side/area clarity policy'
                    quality_failure=dict(reason='actual_bbox_long_side_or_area',message=last_error,boxes_xywh=boxes)
                    continue
                diagnostic=evaluate_group_visibility(cam['camera_position_ned'],cam['camera_orientation_wxyz'],
                    targets,self._group_orientations,self.target_reference,width=bgr.shape[1],height=bgr.shape[0],
                    hfov_deg=self.reported_fov,policy=policy)
                if not diagnostic['accepted']:
                    last_error='Actual pose violates full-mesh unoccluded visibility: '+str(diagnostic['failure'])
                    quality_failure=dict(reason='actual_mesh_visibility',message=last_error,visibility=diagnostic)
                    continue
                self._last_visibility_diagnostics=diagnostic
            render_policy=getattr(self,'render_quality_policy',None)
            if render_policy is not None:
                from group_visibility import evaluate_render_quality
                diagnostic=evaluate_render_quality(bgr,self._last_segmentation_rgb,SEGMENTATION_IDS[:len(targets)],
                    policy=render_policy,channel_order='BGR',segmentation_colors_rgb=PALETTE[:len(targets)],
                    expected_pixels=pixels,expected_boxes_xywh=boxes)
                self._last_render_quality=diagnostic
                if not diagnostic['accepted']:
                    structural={'instance_pixel_count_mismatch','instance_bbox_mismatch'}
                    if any(structural.intersection(target.get('failures',target.get('failure_reasons',[])))
                           for target in diagnostic.get('targets',[])):
                        raise RuntimeError('RGB/segmentation instance extraction disagrees with the capture contract')
                    quality_failure=dict(reason='actual_target_background_contrast',metrics=diagnostic)
                    last_error='Actual target/background contrast or exposure failed'
                    continue
            return result,uv,in_fov,bool(visible)
        if getattr(self,'render_quality_policy',None) is not None and quality_failure is not None:
            raise RenderQualityRejection(quality_failure)
        raise RuntimeError(last_error)
    def cleanup(self):
        pending=list(self.names)
        report=dict(status="complete",destroyed_actors=[],remaining_actors=pending.copy())
        rpc=getattr(self.c,"client",None)
        previous_timeout=getattr(rpc,"_timeout",None)
        try:
            if getattr(self,"_rpc_unresponsive",False):
                report.update(status="skipped_unresponsive",
                              reason="RPC already timed out or disconnected; no more remote cleanup requests")
                print(json.dumps(dict(event="cleanup_skipped",**report)),flush=True)
                return report
            # Only cleanup uses a shorter timeout; ordinary capture keeps 60 s.
            if previous_timeout is not None:rpc._timeout=min(float(previous_timeout),2.)
            self.c.simPause(True)
            for name in pending:
                if not self.c.simDestroyObject(name):raise RuntimeError("Could not destroy actor "+name)
                report["destroyed_actors"].append(name)
                report["remaining_actors"].remove(name)
        except Exception as exc:
            report.update(status="stopped_after_error",reason=str(exc))
            print(json.dumps(dict(event="cleanup_stopped",**report)),flush=True)
        finally:
            self.names=[]
            if previous_timeout is not None:rpc._timeout=previous_timeout
            close=getattr(rpc,"close",None)
            if close is not None:
                try:close()
                except Exception:pass
        return report

def collect(args):
    plan_path=require_batch_path(args.plan,'plans');raw=plan_path.read_bytes();plan=json.loads(raw)
    receipt_fd=getattr(args,'validated_plan_fd',None)
    if receipt_fd is None:
        start_frame=validate_plan(plan)
    else:
        from plan_validation import consume_plan_receipt
        start_frame=consume_plan_receipt(receipt_fd,plan_path,raw)
    frames=plan["frames"]
    movement=motion_parameters(plan["metadata"])
    from plan_validation import is_clear_approach
    clear=is_clear_approach(plan['metadata'])
    expert=is_expert_follow(plan['metadata'])
    unoccluded=is_unoccluded_approach(plan['metadata'])
    out=require_batch_path(args.output,'data')
    if (out.exists() or out.is_symlink()) and not is_preview_only_output(out):
        raise FileExistsError("Refusing to overwrite "+str(out))
    member_assets=resolve_asset_ids(plan["metadata"],args.assets,args.target_scale)
    target_reference=reference_from_metadata(plan['metadata'])
    image_rpc_mode=getattr(args,"image_rpc_mode","serial")
    if image_rpc_mode not in ("serial","paired"):
        raise ValueError("image_rpc_mode must be serial or paired")
    collector=Collector(args.port,image_rpc_mode=image_rpc_mode,render_max_fps=getattr(args,"render_max_fps",120.),
        capture_depth=not unoccluded)
    collector.target_reference=target_reference
    resolution=[int(plan["metadata"].get("image_width",640)),int(plan["metadata"].get("image_height",640))]
    if hasattr(collector,"resolution") and collector.resolution!=resolution:
        raise RuntimeError("Restart City10 with the current image resolution; live settings differ from plan")
    n_targets=len(plan["metadata"]["member_ids"])
    # Collector initialization may take time. Recheck the narrow exception
    # immediately before writing; no metadata/frames/images may already exist.
    if out.exists() or out.is_symlink():
        if not is_preview_only_output(out):
            raise FileExistsError("Output changed or contains capture data: "+str(out))
    else:
        out.mkdir(parents=True,exist_ok=False)
    for name in (("rgb",) if unoccluded else ("rgb","depth")):(out/name).mkdir()
    rows=[];persisted=-1;status="failed";failure=None
    meta=dict(schema_version="city10_group_tracking_v6_distance_driven_frame_png",scene="City_10",
        seed=plan["metadata"]["seed"],capture_mode="direct_pose_fixed_step",
        physics_engine="ExternalPhysicsEngine",image_capture_protocol=f"{image_rpc_mode}_rpc_paused_pose",image_rpc_mode=image_rpc_mode,target_motion_mode="scripted_kinematic_actors",
        image_warmup_order=list(RGB_ONLY_WARMUP_ORDER if unoccluded else DEFAULT_WARMUP_ORDER),
        observer_vehicle="Drone_1",camera_name="0",resolution=resolution,fov_deg=90,
        reported_camera_fov_deg=collector.reported_fov,camera_offset_body_m=plan["metadata"].get("camera_offset_body_m",[.46,0,0]),
        world_frame="AirSim global NED metres; spawn origin (0,0,0)",
        action_frame="full observer body at source frame (forward,right,down)",
        action_definition="exact requested next pose displacement in source body frame and wrapped yaw change; action[t] leads to observation[t+1]",
        actual_action_definition="adjacent recorded poses; no velocity command or flight dynamics execution",
        navigation_step_m=movement["navigation_step_m"],tracking_step_m=movement["tracking_step_m"],
        target_step_m=movement["target_step_m"],frame_interval_s=movement["frame_interval_s"],fixed_step_tolerance_m=.02,
        allow_stationary_actions=(expert and movement.get('observer_step_policy')!='fixed_speed_norm'),tracking_start_frame=start_frame,frame_indexed=True,
        motion_unit="metres_per_frame",yaw_unit="degrees_per_frame",
        min_target_visible_pixels=4,min_target_bbox_size_px=2,fov_margin_px=8,
        planned_frame_count=len(frames),planned_transition_count=len(frames)-1,
        index_semantics="one action per adjacent dataset frame; raw sensor timestamps are only for modality synchronization",
        render_ticks_per_observation=args.render_ticks,
        render_max_fps=collector.render_max_fps,
        render_cap_application="after_initial_engine_ticks",
        plan_file=str(plan_path),planner_metadata=plan["metadata"],
        labels_use_simulator_ground_truth=True,expert_policy="map-checked discrete pose plan with rendered all-target visibility gate",
        asset_appearance=getattr(collector,'appearance_profile',{'enabled':False}),
        segmentation_ids=SEGMENTATION_IDS[:n_targets],segmentation_colors_rgb=PALETTE[:n_targets],group_size=n_targets,
        target_asset_names=member_assets,member_asset_ids=member_assets,target_scale_multiplier=args.target_scale,created_unix_ns=time.time_ns())
    for key in ("formation_spacing_m","formation_spacing_policy","formation_geometry_version","group_size_policy","formation_member_counts","group_asset_id","asset_selection_policy","asset_sampling","map_boundary","map_boundary_quality","max_observer_yaw_step_deg","observer_initial_height_agl_m","observer_initial_ground_z_ned_m",
                "observer_initial_height_reference","ground_surface_source",
                "scenario_spec","uniform_sampling","motion_policy","initial_distance_m","following_camera_distance_m","following_body_distance_m",
                "following_camera_effective_bounds_m","following_visibility_basis","group_structure",
                "motion_mode","initial_observer_azimuth_rad","following_distance_reference","tracking_max_behind_angle_deg",
                "tracking_path_length_m","tracking_transition_count","navigation_path_length_m","length_derivation",
                "observer_detectability_policy","target_reference"):
        if key in plan["metadata"]:meta[key]=plan["metadata"][key]
    if clear:
        meta['schema_version']='city10_group_clear_approach_v7_frame_png'
        for key in ('min_target_visible_pixels','min_target_bbox_size_px','fov_margin_px',
                    'observer_initial_height_agl_bounds_m','camera_termination_distance_m',
                    'clear_visibility_required_all_frames','training_phases','observation_sampling_policy',
                    'formation_spacing_bounds_m','formation_member_count_choices','group_member_count_values','formation_categories',
                    'navigation_frame_count','navigation_step_count','tracking_frame_count','tracking_step_count',
                    'maximum_clear_camera_distance_m','termination','clarity_geometry'):
            if key in plan['metadata']:meta[key]=plan['metadata'][key]
        meta['clear_visibility_required_all_frames']=True
        meta['min_target_bbox_size_px']=float(meta['min_target_bbox_size_px'])
    if unoccluded:
        meta['schema_version']='city10_group_clear_approach_v8_frame_png'
        meta.update(capture_modalities=['rgb','segmentation'],saved_image_modalities=['rgb'],
            depth_saved=False,depth_required=False,segmentation_saved=False,
            target_position_reference='non_blade_mesh_aabb_v1')
        for key in ('scene_family_id','dataset_split_policy','training_sampling_policy','visibility_policy',
                    'visibility_geometry_contract','clarity_calibration','formation_axis_scales','formation_axis_scale_bounds',
                    'sampling_assignment','sampling_assignment_policy','max_observer_attitude_step_deg'):
            if key in plan['metadata']:meta[key]=plan['metadata'][key]
        collector.visibility_policy=meta['visibility_policy']
    else:
        meta.update(DEPTH_METADATA);meta['depth_type']='DepthPerspective'
    if expert:
        meta['schema_version']='city10_group_expert_follow_v9_frame_png'
        for key in ('expert_follow_policy','expert_goal','expert_success','required_qualified_track_frames',
                    'observer_view_policy','observer_fixed_pitch_deg','observer_attitude_policy',
                    'controller_initial_group_velocity_planner_m_s','expert_kind','controller_information',
                    'camera_orientation_body_wxyz','action_space','tracking_frame_count',
                    'camera_termination_distance_m','maximum_clear_camera_distance_m','training_phases',
                    'observation_sampling_policy','clear_visibility_required_all_frames','termination',
                    'min_target_visible_pixels','min_target_bbox_size_px','min_target_bbox_long_side_px',
                    'min_target_bbox_area_px','formation_spacing_bounds_m','formation_member_count_choices'):
            if key in plan['metadata']:meta[key]=plan['metadata'][key]
        meta['expert_policy']=('scripted synchronized fixed-speed track-only trajectory; not flight dynamics'
            if movement.get('observer_step_policy')=='fixed_speed_norm'
            else 'causal current/past-state constrained pose-following teacher; not flight dynamics')
    from group_visibility import render_quality_policy
    render_policy=render_quality_policy(plan['metadata'])
    if render_policy is not None and not render_policy['enabled']:
        meta['render_quality_policy']=render_policy
        meta['render_quality_summary']=dict(status='explicitly_disabled',checked_frames=0,metrics_calibrated=False)
        render_policy=None
    if render_policy is not None:
        meta['render_quality_policy']=render_policy
        meta['capture_render_settings']=collector.capture_render_settings
        meta['render_quality_summary']=dict(status='incomplete',checked_frames=0,metrics_calibrated=False,
            scope='actual RGB and exact instance segmentation, every saved frame; segmentation not retained')
        collector.render_quality_policy=render_policy
    jwrite(out/"metadata.json",meta)
    count=min(len(frames),args.max_frames) if args.max_frames>0 else len(frames)
    progress=tqdm(total=count,desc=f"{out.name} prepare",unit="frame",dynamic_ncols=True,
                  position=getattr(args,"progress_position",0),
                  disable=getattr(args,"no_progress",False))
    try:
        collector.prepare(frames[0],out.name,member_assets,args.target_scale)
        actual_targets=collector.place_group(frames[0]["group_positions_ned"],
            frames[0].get("target_yaw_rad",frames[0]["observer_yaw_rad"]))
        progress.set_description(out.name)
        collector._capture_profile_phase="frames"
        with (out/"frames.jsonl").open("w") as records:
            for idx in range(count):
                sample=frames[idx];phase="track" if idx>=start_frame else "approach"
                collector.capture_context=f"frame {idx} ({phase})"
                captured,uv,in_fov,all_visible=collector.checked_capture(actual_targets,phase=="track" or clear or expert,
                    meta['fov_margin_px'],meta['min_target_visible_pixels'],meta['min_target_bbox_size_px'])
                state,bgr,depth,pixels,boxes,cam=captured
                timestamp=state.pop("timestamp_ns")
                validate_nearest_neighbours(meta,actual_targets,tolerance=.02)
                if "map_boundary" in meta:
                    validate_points_ned([*actual_targets,state["position_ned"]],meta["map_boundary"],tolerance=.02)
                if np.linalg.norm(np.asarray(state["position_ned"])-sample["observer_reference_ned"])>.02:
                    raise RuntimeError("Observer drifted from discrete plan")
                states = [r["observer"] for r in rows]+[state]
                validate_observer_constraints([s["position_ned"] for s in states],
                    np.radians([s["yaw_deg"] for s in states]), meta,
                    position_tolerance=.02, yaw_tolerance_deg=.02)
                observer_geometry=validate_observer_detectability_geometry(actual_targets,state['position_ned'],meta,
                    check_cpi=False)
                collision=collector.c.simGetCollisionInfo(vehicle_name=collector.vehicle)
                fresh=bool(collision.has_collided and int(collision.time_stamp)>collector.collision_baseline)
                if fresh:raise RuntimeError("Observer collision: "+str(collision.object_name))
                center=np.mean(actual_targets,axis=0)
                direction=np.asarray(sample.get("group_motion_direction_ned",
                    np.asarray(frames[min(idx+1,len(frames)-1)]["group_center_ned"])-
                    np.asarray(frames[max(idx-1,0)]["group_center_ned"])),dtype=float)
                direction=direction/np.linalg.norm(direction)
                camera_range=float(np.linalg.norm(center-cam["camera_position_ned"]))
                behind_cos=float(np.dot(np.asarray(cam["camera_position_ned"])-center,direction)/camera_range)
                if phase=="track" and not expert and "following_camera_distance_m" in meta:
                    if abs(camera_range-float(meta["following_camera_distance_m"]))>.05:
                        raise RuntimeError("Actual camera following spacing differs from geometry-selected spacing")
                    body_range=float(np.linalg.norm(center-state["position_ned"]))
                    if abs(body_range-movement["following_body_distance_m"])>.05:
                        raise RuntimeError("Actual body following spacing differs from the frozen camera distance plus body-camera offset")
                    if behind_cos> -math.cos(math.radians(meta.get("tracking_max_behind_angle_deg",60.))):
                        raise RuntimeError("Tracking camera is not behind the moving group")
                row=dict(frame_idx=idx,sim_timestamp_ns=timestamp,
                    phase=phase,planned_phase=sample["phase"],observer=state,
                    group=dict(ids=plan["metadata"]["member_ids"],asset_ids=member_assets,actor_names=collector.names.copy(),
                        positions_ned=actual_targets,center_ned=center.tolist(),motion_direction_ned=direction.tolist(),
                        camera_group_distance_m=camera_range,behind_angle_deg=math.degrees(math.acos(np.clip(-behind_cos,-1,1))),visible_count=sum(p>=meta['min_target_visible_pixels'] for p in pixels),
                        target_visible_pixels=pixels,bboxes_xywh=boxes,projected_uv=uv,all_in_fov=in_fov,all_visible=all_visible),
                    target_visible_pixels=pixels,group_distance_m=float(np.linalg.norm(center-state["position_ned"])),
                    collision=dict(has_collided=fresh,raw_has_collided=bool(collision.has_collided),
                        timestamp_ns=int(collision.time_stamp),object_name=str(collision.object_name)),
                    rgb_path=f"rgb/frame_{idx:05d}.png",
                    camera=cam,action=None,realized_action=None,
                    observer_reference_ned=sample["observer_reference_ned"])
                if not unoccluded:row['depth_path']=f"depth/frame_{idx:05d}.png"
                if target_reference is not None:
                    row['group'].update(position_reference=target_reference['schema'],
                        actor_origins_ned=collector._group_actor_origins,
                        orientations_wxyz=collector._group_orientations)
                if unoccluded:
                    row['group']['occlusion_validation']=collector._last_visibility_diagnostics
                    row['group']['group_occlusion_free']=True
                if expert:
                    for key in ('expert_control_state','expert_goal','expert_qualified','next_observer_step_m','expert_diagnostics'):
                        if key in sample:row[key]=sample[key]
                if 'station_id' in sample:
                    row['station_id']=sample['station_id']
                if observer_geometry is not None:
                    row['observer_detectability_geometry']=observer_geometry
                if rows:
                    prev=rows[-1];delta=np.asarray(state["position_ned"])-prev["observer"]["position_ned"]
                    if timestamp<=prev["sim_timestamp_ns"]:raise RuntimeError("Sensor timestamps did not advance")
                    expected_step=(frames[idx-1]['next_observer_step_m'] if expert else
                        movement["navigation_step_m"] if prev["phase"]=="approach" else movement["tracking_step_m"])
                    if abs(np.linalg.norm(delta)-expected_step)>.02:raise RuntimeError("Actual observer step is not exact")
                    group_steps=np.linalg.norm(np.asarray(actual_targets)-prev["group"]["positions_ned"],axis=1)
                    if not np.all(np.abs(group_steps-movement["target_step_m"])<=.02):raise RuntimeError("Actual target steps differ from the frozen target step")
                    prev["realized_action"]=dict(delta_body_m=(rotation(prev["observer"]["orientation_wxyz"]).T@delta).tolist(),
                        delta_yaw_deg=math.degrees(wrap(math.radians(state["yaw_deg"]-prev["observer"]["yaw_deg"]))),transition_frames=1)
                    if unoccluded:
                        delta_rotation=rotation(prev['observer']['orientation_wxyz']).T@rotation(state['orientation_wxyz'])
                        relative=Rotation.from_matrix(delta_rotation).as_quat()
                        prev['realized_action']['delta_orientation_body_wxyz']=relative[[3,0,1,2]].tolist()
                if not cv2.imwrite(str(out/row["rgb_path"]),bgr):raise OSError("RGB save failed")
                if render_policy is not None:
                    row['render_quality']=dict(collector._last_render_quality,
                        rgb_sha256=hashlib.sha256((out/row['rgb_path']).read_bytes()).hexdigest(),
                        policy_sha256=hashlib.sha256(json.dumps(render_policy,sort_keys=True,
                            separators=(',',':'),allow_nan=False).encode()).hexdigest())
                    meta['render_quality_summary']['checked_frames']=idx+1
                if not unoccluded:write_depth_png(out/row['depth_path'],depth)
                if rows:
                    records.write(json.dumps(rows[-1],separators=(",",":"))+"\n");records.flush();persisted=idx-1
                rows.append(row)
                progress.set_postfix(phase=phase,visible=f"{row['group']['visible_count']}/{n_targets}",refresh=False)
                progress.update(1)
                if idx+1==count:break
                next_sample=frames[idx+1];next_pos=np.asarray(next_sample["observer_reference_ned"])
                delta=next_pos-np.asarray(state["position_ned"])
                row["action"]=dict(stage=phase,delta_body_m=(rotation(state["orientation_wxyz"]).T@delta).tolist(),
                    delta_yaw_deg=math.degrees(wrap(next_sample["observer_yaw_rad"]-math.radians(state["yaw_deg"]))),
                    target_position_ned=next_pos.tolist(),target_yaw_deg=math.degrees(next_sample["observer_yaw_rad"]),
                    translation_step_m=(float(np.linalg.norm(delta)) if expert and movement.get('observer_step_policy')!='fixed_speed_norm' else
                        movement["navigation_step_m"] if phase=="approach" else movement["tracking_step_m"]),transition_frames=1)
                if expert:row['action']['action_space']='body_delta_xyz_yaw_deg'
                if unoccluded:
                    next_q=np.asarray(next_sample['observer_orientation_wxyz'])
                    relative=Rotation.from_matrix(rotation(state['orientation_wxyz']).T@rotation(next_q)).as_quat()
                    row['action'].update(target_orientation_wxyz=next_q.tolist(),
                        delta_orientation_body_wxyz=relative[[3,0,1,2]].tolist())
                actual_targets=collector.place_group(next_sample["group_positions_ned"],
                    next_sample.get("target_yaw_rad",next_sample["observer_yaw_rad"]))
                collector.set_observer(next_pos,next_sample["observer_yaw_rad"],next_sample.get('observer_orientation_wxyz'))
                collector.advance(args.render_ticks)
            rows[-1]["action"]=None;rows[-1]["realized_action"]=None
            records.write(json.dumps(rows[-1],separators=(",",":"))+"\n");persisted=len(rows)-1
        collector._capture_profile_phase="finalize"
        geometry=validate_observer_detectability_geometry(
            [row['group']['positions_ned'] for row in rows],[row['observer']['position_ned'] for row in rows],meta)
        if geometry is not None:meta['observer_detectability_geometry']=geometry
        sampling=validate_station_sampling_geometry(meta,rows)
        if sampling is not None:meta['station_sampling_geometry']=sampling
        if render_policy is not None:
            if len(rows)!=len(frames):raise RuntimeError('Render qualification requires every planned frame')
            meta['render_quality_summary']['status']='passed'
        status="complete"
    except (Exception,KeyboardInterrupt) as exc:
        if isinstance(exc,RPC_FAILURES):collector._rpc_unresponsive=True
        failure="Interrupted by user" if isinstance(exc,KeyboardInterrupt) else str(exc)
        if isinstance(exc,RenderQualityRejection):
            meta['failure_kind']='render_quality_rejection'
            meta['failure_diagnostics']=dict(frame_idx=len(rows),**exc.diagnostics)
            meta['render_quality_summary']['status']='rejected'
            rejected=getattr(collector,'_last_render_bgr',None)
            if rejected is not None:
                rejected_path=out/'rejected_frame.png'
                if cv2.imwrite(str(rejected_path),rejected):
                    meta['failure_diagnostics'].update(rejected_rgb_path=rejected_path.name,
                        rejected_rgb_sha256=hashlib.sha256(rejected_path.read_bytes()).hexdigest())
                else:
                    meta['failure_kind']='rejected_frame_write_failure'
                    meta['failure_diagnostics']['write_error']='Unable to persist rejected frame; do not redraw as a quality failure'
        traceback.print_exc()
    finally:
        progress.set_postfix(status=status,refresh=False)
        progress.close()
        if rows and persisted<len(rows)-1:
            rows[-1]["action"]=None;rows[-1]["realized_action"]=None
            with (out/"frames.jsonl").open("a") as records:records.write(json.dumps(rows[-1],separators=(",",":"))+"\n")
        track_travel=sum(float(np.linalg.norm(np.asarray(rows[i+1]["observer"]["position_ned"])-rows[i]["observer"]["position_ned"]))
                         for i in range(start_frame,len(rows)-1))
        nav_travel=sum(float(np.linalg.norm(np.asarray(rows[i+1]["observer"]["position_ned"])-rows[i]["observer"]["position_ned"]))
                       for i in range(min(start_frame,len(rows)-1)))
        meta.update(status=status,failure=failure,frame_count=len(rows),transition_count=max(0,len(rows)-1),
            navigation_action_count=min(start_frame,max(0,len(rows)-1)),
            actual_tracking_transition_count=max(0,len(rows)-1-start_frame),
            actual_tracking_path_length_m=track_travel,actual_navigation_path_length_m=nav_travel,
            track_frame_count=sum(x["phase"]=="track" for x in rows),
            last_image_request=getattr(collector,"last_image_request",None))
        jwrite(out/"metadata.json",meta)
        collector._capture_profile_phase="cleanup"
        cleanup=collector.cleanup()
        meta["capture_rpc_timing"]=collector.rpc_timing_summary()
        if cleanup is not None:
            meta["cleanup"]=cleanup
        jwrite(out/"metadata.json",meta)
    if status!="complete":raise SystemExit(1)
    print(json.dumps(dict(status=status,frames=len(rows),output=str(out))),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validated-plan-fd",type=int,help=argparse.SUPPRESS)
    parser.add_argument("--plan",required=True);parser.add_argument("--output",required=True)
    parser.add_argument("--port",type=int,default=42110);parser.add_argument("--max-frames",type=int,default=0)
    parser.add_argument("--render-ticks",type=int,default=3,help="Engine render updates per dataset observation; independent of movement step")
    parser.add_argument("--render-max-fps",type=float,default=120.,help="Bounded Unreal render cap (1..120); independent of dataset frame_interval_s")
    parser.add_argument("--image-rpc-mode",choices=("serial","paired"),default="paired",help="Paired RGB+segmentation; depth is requested only by legacy capture contracts; warmup remains serial")
    parser.add_argument("--assets",default="random",help="random uses one UAV1..UAV20 model frozen for the whole group; an explicit model must match the plan");parser.add_argument("--target-scale",type=float,default=3.0)
    parser.add_argument("--no-progress",action="store_true",help="Disable the per-frame progress bar")
    parser.add_argument("--progress-position",type=int,default=0,help=argparse.SUPPRESS)
    collect(parser.parse_args())
