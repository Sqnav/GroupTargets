"""DINOv3 training/evaluation on authenticated published RGB and existing splits."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback
from collections import defaultdict

# Private evaluation dependency; leaves the shared project interpreter intact.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'.envs/dinov3_packages'))

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.transforms import functional as TF
from torchvision.ops import box_iou
from tqdm import tqdm

from .dinov3_detector import ARCHITECTURE, INITIAL, INITIAL_SHA, ROOT, DEFAULT_WEIGHTS, build_model, sha256
from ..layout import result_path

WORKSPACE = ROOT.parent


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def save_checkpoint(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def write_frozen(path, value):
    if Path(path).exists() and read(path) != value:
        raise ValueError('Training implementation/source binding changed; use a new output directory')
    write(path, value)


# Only this exact previous trainer may migrate its source identity for batch resumption.
BATCH_RESUME_PREVIOUS_SHA = "e1b62982332d3f1336eff1c04f4fd42367fabf945a17b27dd117f759eebca8e2"
BATCH_RESUME_BATCH16_SHA = "618fe9ff782c1fd2d863eeb47de92c2dba8a61ce464ce9013ce91624ea426c24"
ELASTIC_GPU_PREVIOUS_SHA = "5fcbf78dd0293096d50f543938fec289ec242a4c2a554fa1d5890655cce3a7b4"


def compatible_resume_config(old,new):
    """Resume at an epoch boundary with any positive GPU count and batch size."""
    def count(config):
        ids=config.get('gpus',[])
        return len(ids) if isinstance(ids,list) else len(str(ids).split(','))
    excluded={'batch_per_gpu','gpus'}
    return (int(new['batch_per_gpu'])>0 and count(old)>0 and count(new)>0 and
        {k:v for k,v in old.items() if k not in excluded}=={k:v for k,v in new.items() if k not in excluded})


def publish_run_manifest(path,candidate):
    """Record the approved batch transition while preserving all other bindings."""
    path=Path(path)
    if not path.exists():write(path,candidate);return
    previous=read(path);history=previous.get('configuration_transitions',[])
    normalized={k:v for k,v in previous.items() if k!='configuration_transitions'}
    if normalized==candidate:return
    if not compatible_resume_config(previous['config'],candidate['config']):raise ValueError('Incompatible detector resume configuration')
    excluded={'config','source_sha256','configuration_transitions'}
    if {k:v for k,v in previous.items() if k not in excluded}!={k:v for k,v in candidate.items() if k not in excluded}:
        raise ValueError('Detector data or initialization binding changed')
    source_key=str(Path(__file__).relative_to(WORKSPACE))
    old_sources=previous['source_sha256'];new_sources=candidate['source_sha256']
    if {k:v for k,v in old_sources.items() if k!=source_key}!={k:v for k,v in new_sources.items() if k!=source_key}:
        raise ValueError('Detector model/vendor source changed')
    if old_sources[source_key]!=new_sources[source_key]:
        old_batch=previous['config']['batch_per_gpu'];new_batch=candidate['config']['batch_per_gpu']
        approved=((old_sources[source_key]==BATCH_RESUME_PREVIOUS_SHA and old_batch==4 and new_batch in (8,16))
            or (old_sources[source_key]==BATCH_RESUME_BATCH16_SHA and old_batch==16 and new_batch==8)
            or old_sources[source_key]==ELASTIC_GPU_PREVIOUS_SHA)
        if not (approved and new_sources[source_key]==sha256(__file__)):
            raise ValueError('Unapproved training source change')
    checkpoint=path.parent/'last.pt'
    event=dict(previous_batch_per_gpu=previous['config']['batch_per_gpu'],batch_per_gpu=candidate['config']['batch_per_gpu'],
        previous_gpus=previous['config']['gpus'],gpus=candidate['config']['gpus'],
        previous_source_sha256=old_sources,source_sha256=new_sources,
        resumed_checkpoint_sha256=sha256(checkpoint) if checkpoint.is_file() else None,
        previous_manifest_sha256=sha256(path),updated_unix=time.time())
    write(path,dict(candidate,configuration_transitions=history+[event]))


def resumed_progress(last,batches_per_epoch,global_batch):
    start=int(last['epoch'])+1
    old_global=int(last['config']['batch_per_gpu'])*len(last['config']['gpus'])
    return dict(step=start*batches_per_epoch,optimizer_steps=last.get('optimizer_steps',last['steps']),
        reference_global_batch=last.get('schedule_reference_global_batch',old_global))


def learning_rate_multiplier(step,total,warmup_steps,global_batch,reference_global_batch):
    warmup=min(1.,(step+1)*global_batch/(warmup_steps*reference_global_batch))
    return warmup*.5*(1+math.cos(math.pi*step/total))


def dataset_paths(config):
    data = Path(config.get('data_root', Path(config.get('dataset_root', ROOT.parent/'dataset_construction'))/'data')).expanduser().resolve()
    return data, data/'plans', ROOT.parents[1]/'results/joint_processing/dataset_construction/reports'


from .partitions import read_splits,validation_key,identity as partition_identity

def dataset_inventory(config):
    """Authenticate current published RGB/labels without historical IQ jobs."""
    data, _, _ = dataset_paths(config)
    if not data.is_dir(): raise ValueError('Dataset directory is missing')
    protocol, index, splits = (read(data/name) for name in ('protocol.json','dataset.json','splits.json'))
    protocol_sha = sha256(data/'protocol.json')
    if (protocol.get('schema') not in ('optical_center_dataset_v1','rendered_optical_center_dataset_v1') or index.get('protocol_sha256')!=protocol_sha
            or splits!=protocol['splits'] or index['counts']!=protocol['counts']):
        raise ValueError('Published dataset identity/splits differ')
    splits=read_splits(data,protocol,config)
    names=sorted(protocol['episodes'])
    if len(names)!=config['expected_episodes'] or sorted(p.name for p in data.glob('episode_*') if p.is_dir())!=names:
        raise ValueError('Published episode coverage differs')
    if set(splits) not in ({'train','validation'},{'train','val','test'}) or sorted(n for part in splits.values() for n in part)!=names:
        raise ValueError('Every episode must belong to exactly one training/evaluation partition')
    role_by_name={n:role for role,part in splits.items() for n in part}
    indexed={r['episode_id']:r for r in index['episodes']}
    if sorted(indexed)!=names or len(index['episodes'])!=len(names):raise ValueError('Published index coverage differs')
    records=[];families={};phases=set();total=0
    for name in tqdm(names,desc='Verify RGB dataset',unit='episode'):
        folder=data/name;expected=protocol['episodes'][name]
        for relative in ('metadata.json','frames.jsonl'):
            if sha256(folder/relative)!=expected['files'][relative]:raise ValueError('RGB/label source changed: '+name+'/'+relative)
        meta=read(folder/'metadata.json')
        rows=[json.loads(s) for s in (folder/'frames.jsonl').read_text().splitlines() if s.strip()]
        if (meta.get('status')!='complete' or len(rows)!=expected['frames'] or meta.get('frame_count')!=len(rows)
                or indexed[name]['frames']!=len(rows) or [r['frame_idx'] for r in rows]!=list(range(len(rows)))):
            raise ValueError('Incomplete RGB labels: '+name)
        if len(expected['rgb'])!=len(rows):raise ValueError('RGB source inventory count differs')
        for row,rgb in zip(rows,expected['rgb']):
            relative=Path(row['rgb_path'])
            if relative.is_absolute() or '..' in relative.parts or str(relative)!=rgb['path']:
                raise ValueError('Invalid RGB source path')
            path=folder/relative
            if path.is_symlink() or not path.is_file():raise ValueError('Missing real RGB: '+str(path))
            info=path.stat()
            if [info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns]!=[rgb[k] for k in ('device','inode','size','mtime_ns')]:
                raise ValueError('Published RGB identity changed: '+str(path))
            phases.add(row['phase'])
        family=meta.get('scenario_spec',{}).get('scene_family_id')
        if not family:raise ValueError('Missing scene-family identity: '+name)
        role=role_by_name[name]
        if family in families and families[family]!=role:raise ValueError('Scene family crosses dataset splits: '+family)
        families[family]=role;total+=len(rows)
        records.append(dict(episode=name,frames_sha256=expected['files']['frames.jsonl'],
            metadata_sha256=expected['files']['metadata.json'],frames=len(rows),scene_family_id=family))
    if total!=protocol['counts']['frames']:raise ValueError('Published total frame count differs')
    return dict(schema='dinov3_rgb_manifest_v1',dataset_protocol_sha256=protocol_sha,
        dataset_index_sha256=sha256(data/'dataset.json'),splits_sha256=sha256(data/'splits.json'),
        request=dict(selected_phases=sorted(phases),partition='sequential episode 800/200 split' if 'validation' in splits else 'existing published episode/family split'),
        episodes=records,splits={r:dict(episode_ids=part) for r,part in splits.items()})


def publication_ready(config):
    try:
        dataset_inventory(config)
        return True
    except (OSError,ValueError,KeyError,TypeError):
        return False


def prepare(config):
    manifest=dataset_inventory(config)
    output=Path(config['output']);output.mkdir(parents=True,exist_ok=True)
    path=output/'split_manifest.json'
    if path.exists() and read(path)!=manifest:raise ValueError('Existing training split/source differs; use a new output directory')
    write(path,manifest)
    summaries=export_frames(config,path)
    write(output/'dataset_summary.json',dict(splits=summaries,
        source_receipt=dict(dataset_protocol_sha256=manifest['dataset_protocol_sha256']),
        holdout_scope='Fixed episode split; same simulator domain, not unseen assets/maps'))
    return summaries


def export_frames(config, manifest):
    """Export RGB/boxes from a verified immutable partition (also used by smoke tests)."""
    output = Path(config["output"])
    data, _, _ = dataset_paths(config)
    frozen = read(manifest)
    indexed = {r["episode"]: r for r in frozen["episodes"]}
    summaries = {}
    for role, partition in frozen["splits"].items():
        records = []
        for episode in tqdm(partition['episode_ids'],desc='Prepare '+role,unit='episode'):
            directory = data / episode
            if sha256(directory / "frames.jsonl") != indexed[episode]["frames_sha256"]:
                raise ValueError("Source frame labels changed")
            metadata = read(directory / "metadata.json")
            width, height = metadata["resolution"]
            for row in (json.loads(s) for s in (directory / "frames.jsonl").read_text().splitlines() if s.strip()):
                # This batch explicitly trains on all clear-approach phases.
                if row["phase"] not in frozen["request"].get("selected_phases", ["track"]):
                    continue
                relative = Path(row["rgb_path"])
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError("Unsafe RGB path")
                rgb = directory / relative
                boxes = np.asarray(row["group"]["bboxes_xywh"], dtype=float).reshape(-1, 4)
                if (not np.isfinite(boxes).all() or (boxes[:, :2] < 0).any()
                    or (boxes[:, 2:] <= 0).any() or (boxes[:, 0] + boxes[:, 2] > width).any()
                    or (boxes[:, 1] + boxes[:, 3] > height).any()):
                    raise ValueError(f"Invalid detection labels: {episode}/{row['frame_idx']}")
                records.append(dict(id=len(records) + 1, episode_id=episode, frame_idx=row["frame_idx"],
                    phase=row["phase"], width=width, height=height, source_rgb=str(rgb),
                    rgb_sha256=sha256(rgb), boxes_xywh=boxes.tolist()))
        artifact = dict(split_manifest_sha256=sha256(manifest), records=records)
        path = output / f"{role}_data.json"
        if path.exists() and read(path) != artifact:
            raise ValueError("Existing prepared detector data differs; refusing silent overwrite")
        write(path, artifact)
        summaries[role] = dict(episodes=len(partition["episode_ids"]), frames=len(records),
                              targets=sum(len(r["boxes_xywh"]) for r in records), sha256=sha256(path))
    return summaries


class FrameDataset(Dataset):
    def __init__(self, records, augment=False):
        self.records, self.augment = records, augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        raw = Path(row["source_rgb"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["rgb_sha256"]:
            raise ValueError("RGB changed after binding: " + row["source_rgb"])
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if image.size != (row["width"], row["height"]):
            raise ValueError("RGB size disagrees with labels")
        boxes = torch.tensor(row["boxes_xywh"], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        if self.augment:
            if random.random() < 0.5:
                image = TF.hflip(image)
                boxes[:, [0, 2]] = image.width - boxes[:, [2, 0]]
            image = TF.adjust_brightness(image, random.uniform(.9, 1.1))
            image = TF.adjust_contrast(image, random.uniform(.9, 1.1))
        return TF.to_tensor(image), dict(boxes=boxes, labels=torch.ones(len(boxes), dtype=torch.int64),
                                       image_id=torch.tensor(row["id"]))


class EpisodeSampler(Sampler):
    """Equal episode contribution; cyclic per-episode permutations cover long tracks."""
    def __init__(self, records, count, seed, rank=0, world=1):
        self.groups = defaultdict(list)
        for i, row in enumerate(records):
            self.groups[row["episode_id"]].append(i)
        self.count, self.seed, self.rank, self.world, self.epoch = count, seed, rank, world, 0

    def __len__(self):
        return math.ceil(len(self.groups) * self.count / self.world)

    def __iter__(self):
        selected = []
        for episode, indices in sorted(self.groups.items()):
            ordered = indices.copy()
            random.Random(f"{self.seed}:{episode}").shuffle(ordered)
            selected.extend(ordered[(self.epoch * self.count + i) % len(ordered)] for i in range(self.count))
        random.Random(self.seed + self.epoch).shuffle(selected)
        selected += selected[:(-len(selected)) % self.world]
        return iter(selected[self.rank::self.world])


def collate(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)


def seed_worker(worker):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def match_predictions(records, predictions):
    """Match once in descending score order; lower scores cannot change earlier matches."""
    grouped = defaultdict(list)
    for prediction in predictions:
        grouped[prediction["image_id"]].append(prediction)
    matches = {}
    for row in records:
        truth = torch.tensor(row["boxes_xywh"], dtype=torch.float32).reshape(-1, 4)
        truth[:, 2:] += truth[:, :2]
        detections = sorted(grouped[row["id"]], key=lambda p: -p["score"])
        boxes = torch.tensor([p["bbox"] for p in detections], dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]
        overlaps = box_iou(boxes, truth).numpy()
        scores, true_positives, used = [], [], set()
        for prediction, overlap in zip(detections, overlaps):
            eligible = [i for i in range(len(truth)) if i not in used and overlap[i] >= .5]
            if eligible:
                used.add(max(eligible, key=lambda i: overlap[i]))
            scores.append(prediction["score"])
            true_positives.append(bool(eligible))
        matches[row["id"]] = (np.asarray(scores), np.asarray(true_positives, dtype=bool))
    return matches


def operating_metrics(records, predictions, threshold, matches=None):
    """Score-ordered, one-to-one IoU>=.5 matching; duplicates count as false positives."""
    matches = match_predictions(records, predictions) if matches is None else matches
    tp = fp = count = whole = 0
    by_episode = defaultdict(lambda: dict(tp=0, fp=0, gt=0, frames=0, complete_frames=0))
    for row in records:
        scores, true_positives = matches[row["id"]]
        selected = scores >= threshold
        local_tp = int(true_positives[selected].sum())
        local_fp = int(selected.sum()) - local_tp
        n_truth = len(row["boxes_xywh"])
        tp += local_tp
        fp += local_fp
        count += n_truth
        complete = local_tp == n_truth
        whole += int(complete)
        e = by_episode[row["episode_id"]]
        for key, value in dict(tp=local_tp, fp=local_fp, gt=n_truth, frames=1, complete_frames=int(complete)).items():
            e[key] += value
    precision, recall = tp / max(tp + fp, 1), tp / max(count, 1)
    return dict(threshold=float(threshold), iou_threshold=.5, tp=tp, fp=fp, fn=count-tp,
                precision=precision, recall=recall, f2=5*precision*recall/max(4*precision+recall, 1e-12),
                all_members_detected_frame_fraction=whole/max(len(records), 1), by_episode=dict(by_episode))


def summarize(records, predictions, threshold=None):
    from faster_coco_eval import COCO, COCOeval_faster
    coco = COCO()
    annotations = []
    for row in records:
        for box in row["boxes_xywh"]:
            annotations.append(dict(id=len(annotations)+1, image_id=row["id"], category_id=1,
                                    bbox=box, area=box[2]*box[3], iscrowd=0))
    coco.dataset = dict(info={}, images=[dict(id=r["id"], width=r["width"], height=r["height"]) for r in records],
                        annotations=annotations, categories=[dict(id=1, name="drone")])
    with contextlib.redirect_stdout(io.StringIO()):
        coco.createIndex()
        if predictions:
            predicted = coco.loadRes(predictions)
        else:
            predicted = COCO()
            predicted.dataset = dict(coco.dataset, annotations=[])
            predicted.createIndex()
        evaluator = COCOeval_faster(coco, predicted, "bbox")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    if threshold is None:
        matches = match_predictions(records, predictions)
        candidates = [operating_metrics(records, predictions, t, matches) for t in [.005, .01, .02, *np.arange(.05, 1., .05)]]
        feasible = [p for p in candidates if p["precision"] >= .98]
        operating = max(feasible, key=lambda p: (p["recall"], p["precision"])) if feasible else max(candidates, key=lambda p:p["f2"])
        operating["selection"] = "validation_max_recall_at_precision_0.98_else_max_F2"
        operating["precision_constraint_met"] = bool(feasible)
    else:
        operating = operating_metrics(records, predictions, threshold)
        operating["selection"] = "frozen_validation_threshold"
    return dict(ap=float(evaluator.stats[0]), ap50=float(evaluator.stats[1]), ap75=float(evaluator.stats[2]),
                ap_small=float(evaluator.stats[3]), ar100=float(evaluator.stats[8]), operating_point=operating,
                score_calibrated=False)


@torch.inference_mode()
def evaluate(model, records, config, device, rank=0, world=1, threshold=None):
    start = time.monotonic()
    model.eval()
    dataset = FrameDataset(records[rank::world])
    loader = DataLoader(dataset, batch_size=config["batch_per_gpu"], num_workers=config["workers_per_gpu"],
                        collate_fn=collate, pin_memory=True)
    predictions = []
    for images, targets in tqdm(loader, desc="validation/test", disable=rank!=0, dynamic_ncols=True):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=='cuda'):
            result = model([i.to(device, non_blocking=True) for i in images])
        for target, prediction in zip(targets, result):
            boxes = prediction["boxes"].float().cpu()
            boxes[:, 2:] -= boxes[:, :2]
            for box, score in zip(boxes.tolist(), prediction["scores"].float().cpu().tolist()):
                predictions.append(dict(image_id=int(target["image_id"]), category_id=1, bbox=box, score=score))
    if world > 1:
        parts = [None] * world
        dist.all_gather_object(parts, predictions)
        predictions = [p for part in parts for p in part]
    if rank == 0:
        result = summarize(records, predictions, threshold)
        result["evaluation_wall_s"] = time.monotonic() - start
        result["frames"] = len(records)
        return result, predictions
    return None, None


def train(config):
    rank, world, local = (int(os.environ.get(k, default)) for k, default in [("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)])
    if world > 1:
        dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.set_num_threads(4)
    torch.manual_seed(config["seed"])
    output = Path(config["output"])
    if config.get("architecture") != ARCHITECTURE:
        raise ValueError("Unexpected detector architecture in training configuration")
    manifest = output / "split_manifest.json"
    manifest_sha = sha256(manifest)
    if not publication_ready(config):
        raise RuntimeError("Dataset publication changed before training")
    data = {}
    summary = read(output / "dataset_summary.json")
    for role in summary["splits"]:
        if sha256(output / f"{role}_data.json") != summary["splits"][role]["sha256"]:
            raise ValueError("Prepared RGB/label export changed after binding")
        artifact = read(output / f"{role}_data.json")
        if artifact["split_manifest_sha256"] != manifest_sha:
            raise ValueError("Prepared dataset partition mismatch")
        data[role] = artifact["records"]
    model = build_model(config).to(device)
    dino_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (dino_params if name.startswith("backbone.dino.") else head_params).append(parameter)
    optimizer = torch.optim.AdamW([dict(params=dino_params, lr=config["backbone_lr"], base_lr=config["backbone_lr"]),
                                 dict(params=head_params, lr=config["head_lr"], base_lr=config["head_lr"])],
                                weight_decay=config["weight_decay"])
    start_epoch, steps, best = 0, 0, -1.
    last=None;optimizer_steps=0;reference_global_batch=world*config["batch_per_gpu"]
    if (output / "last.pt").exists():
        last = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        if last["split_manifest_sha256"] != manifest_sha or not compatible_resume_config(last["config"],config):
            raise ValueError("Resume configuration/data mismatch")
        model.load_state_dict(last["model"], strict=True)
        optimizer.load_state_dict(last["optimizer"])
        start_epoch, steps, best = last["epoch"] + 1, last["steps"], last["best_ap"]
    raw_model = model
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local], broadcast_buffers=False)
    sampler = EpisodeSampler(data["train"], config["frames_per_episode_per_epoch"], config["seed"], rank, world)
    dataset = FrameDataset(data["train"], augment=True)
    loader = DataLoader(dataset, batch_size=config["batch_per_gpu"], sampler=sampler,
                        num_workers=config["workers_per_gpu"], collate_fn=collate, pin_memory=True,
                        worker_init_fn=seed_worker)
    total = len(loader) * config["epochs"]
    if last is not None:
        schedule=resumed_progress(last,len(loader),world*config['batch_per_gpu'])
        steps=schedule['step'];optimizer_steps=schedule['optimizer_steps'];reference_global_batch=schedule['reference_global_batch']
    started, resumed_steps = time.monotonic(), steps
    for epoch in range(start_epoch, config["epochs"]):
        random.seed(config["seed"] + epoch * world + rank)
        np.random.seed(config["seed"] + epoch * world + rank)
        torch.manual_seed(config["seed"] + epoch * world + rank)
        sampler.epoch = epoch
        model.train()
        progress = tqdm(loader, desc=f"epoch {epoch+1}/{config['epochs']}", disable=rank!=0, dynamic_ncols=True)
        sums = defaultdict(float)
        for batch_index, (images, targets) in enumerate(progress):
            multiplier = learning_rate_multiplier(steps,total,config["warmup_steps"],world*config["batch_per_gpu"],reference_global_batch)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * multiplier
            images = [i.to(device, non_blocking=True) for i in images]
            targets = [{k:v.to(device, non_blocking=True) for k,v in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                losses = model(images, targets)
                loss = sum(losses.values())
            finite = torch.isfinite(loss).int()
            if world > 1:
                dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            if not finite:
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {steps}")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            keys = sorted(losses)
            vector = torch.stack([losses[k].detach().float() for k in keys])
            if world > 1:
                dist.all_reduce(vector)
                vector /= world
            values = dict(zip(keys, vector.cpu().tolist()))
            steps += 1
            optimizer_steps += 1
            for k,v in values.items():
                sums[k] += v
            if rank == 0:
                elapsed = time.monotonic() - started
                eta = elapsed / max(steps-resumed_steps, 1) * (total-steps)
                progress.set_postfix(loss=f"{sum(values.values()):.4f}", step=f"{steps}/{total}", ETA=str(datetime.timedelta(seconds=int(eta))))
                if steps % 10 == 0 or batch_index+1 == len(loader):
                    event = dict(status="training", epoch=epoch+1, epochs=config["epochs"], step=steps,
                                 total_steps=total,optimizer_steps=optimizer_steps,batch_per_gpu=config["batch_per_gpu"], epoch_step=batch_index+1, epoch_steps=len(loader),
                                 losses=values, loss=sum(values.values()), gradient_norm=float(norm),
                                 elapsed_s=elapsed, eta_s=eta, updated_unix=time.time())
                    write(output / "training_status.json", event)
                    with (output / "losses.jsonl").open("a") as stream:
                        stream.write(json.dumps(event) + "\n")
        if rank == 0:
            write(output / "training_status.json", dict(status="validating", epoch=epoch+1, epochs=config["epochs"],
                step=steps, total_steps=total, elapsed_s=time.monotonic()-started, updated_unix=time.time()))
        validation, predictions = evaluate(raw_model, data[validation_key(data)], config, device, rank, world)
        if rank == 0:
            improved = validation["ap"] > best
            best = max(best, validation["ap"])
            checkpoint = dict(architecture=ARCHITECTURE, model=raw_model.state_dict(), optimizer=optimizer.state_dict(),
                epoch=epoch, steps=steps,optimizer_steps=optimizer_steps,schedule_reference_global_batch=reference_global_batch, best_ap=best, config=config, validation=validation,
                split_manifest_sha256=manifest_sha, training_partition_sha256=partition_identity(config['data_root'],config), initialization_sha256=INITIAL_SHA,
                initialization="DINOv3 backbone only, COCO-adapted public checkpoint; new detection heads")
            save_checkpoint(output / "last.pt", checkpoint)
            if improved:
                save_checkpoint(output / "best.pt", {k:v for k,v in checkpoint.items() if k!="optimizer"})
            report = dict(epoch=epoch+1, steps=steps, train_losses={k:v/len(loader) for k,v in sums.items()},
                          validation=validation, checkpoint_improved=improved)
            with (output / "epochs.jsonl").open("a") as stream:
                stream.write(json.dumps(report) + "\n")
            write(output / "validation_predictions.json", predictions)
            write(output / "validation.json", validation)
            print(f"epoch {epoch+1}: val AP={validation['ap']:.5f}, AP50={validation['ap50']:.5f}, "
                  f"recall={validation['operating_point']['recall']:.5f}", flush=True)
        if world > 1:
            dist.barrier()
    best_checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=False)
    raw_model.load_state_dict(best_checkpoint["model"], strict=True)
    threshold = best_checkpoint["validation"]["operating_point"]["threshold"]
    final_role='test' if data.get('test') else validation_key(data)
    final_metrics,predictions=evaluate(raw_model,data[final_role],config,device,rank,world,threshold)
    if rank==0:
        final_metrics.update(checkpoint_sha256=sha256(output/'best.pt'),checkpoint_epoch=best_checkpoint['epoch']+1,
            split_manifest_sha256=manifest_sha,threshold_source='best checkpoint validation only')
        label='test' if final_role=='test' else 'validation'
        write(output/f'{label}.json',final_metrics);write(output/f'{label}_predictions.json',predictions)
        write(output/'training_status.json',dict(status='complete',step=steps,total_steps=total,
            elapsed_s=time.monotonic()-started,**{label:final_metrics}))
    if world>1:dist.destroy_process_group()


def coordinator(config_path):
    config_path = Path(config_path).resolve()
    config = read(config_path)
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".coordinator.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        frozen = output / "config.json"
        if frozen.exists() and read(frozen) != config and not compatible_resume_config(read(frozen),config):
            raise ValueError("Queued run config already frozen")
        write(frozen, config)
        status_path = output / "queue_status.json"
        if (output / "training_status.json").exists() and read(output / "training_status.json").get("status") == "complete":
            if read(output/'split_manifest.json') != dataset_inventory(config):
                raise ValueError('Completed training is bound to a different dataset')
            write(status_path, dict(status="complete", note="Existing completed run; training not restarted"))
            return
        try:
            write(status_path, dict(status="preparing_dataset", pid=os.getpid(), updated_unix=time.time()))
            summary = prepare(config)
            vendor = ROOT / "third_party/dinov3"
            sources = {str(p.relative_to(WORKSPACE)):sha256(p) for p in [Path(__file__), ROOT/"scripts/dinov3_detector.py", *sorted(vendor.rglob("*.py"))]}
            partition = read(output / "split_manifest.json")
            publish_run_manifest(output / "run_manifest.json", dict(architecture=ARCHITECTURE, config=config,
                source_sha256=sources, initialization_path=str(INITIAL), initialization_sha256=INITIAL_SHA,
                initialization_scope="Only backbone.dinov3 tensors from public COCO checkpoint; no old UAV weights or DEIM head",
                split_manifest_sha256=sha256(output/"split_manifest.json"), dataset_summary=summary,
                selected_phases=partition["request"].get("selected_phases", ["track"]),
                sampling=dict(policy="equal episode, cyclic shuffled frames", frames_per_episode_per_epoch=config["frames_per_episode_per_epoch"]),
                training_episode_ids=partition["splits"]["train"]["episode_ids"],
                validation_episode_ids=partition["splits"][validation_key(partition["splits"])]["episode_ids"],
                test_episode_ids=partition["splits"].get("test",{}).get("episode_ids",[]),
                torch_version=torch.__version__, seed=config["seed"], uncertainty_calibrated=False,
                test_policy="Separate TEST after selection" if "test" in partition["splits"] else "No separate TEST; final 200 episodes are validation"))
            selected=[str(u) for u in config['gpus']]
            lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid','--format=csv,noheader,nounits'],text=True).splitlines()
            by_index={line.split(',')[0].strip():line.split(',')[1].strip() for line in lines}
            uuids=[by_index.get(u,u) for u in selected]
            if not uuids or len(set(uuids))!=len(uuids) or not set(uuids)<=set(by_index.values()):
                raise ValueError('Configured training GPUs are missing or duplicated')
            print('Prepared data; waiting for selected GPUs if occupied: '+','.join(uuids),flush=True)
            while True:
                query = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"], text=True)
                occupied = [line for line in query.splitlines() if any(u in line for u in uuids)]
                if not occupied:
                    break
                write(status_path, dict(status="waiting_for_gpu_release", occupied=occupied, updated_unix=time.time()))
                time.sleep(30)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(uuids), OMP_NUM_THREADS="4",
                       PYTHONUNBUFFERED="1", PYTHONPATH=str(WORKSPACE))
            command = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(uuids)}",
                       "-m", "uav_vision.scripts.dinov3_training", "--config", str(frozen), "--train"]
            child = subprocess.Popen(command,cwd=WORKSPACE,env=env)
            write(status_path,dict(status='training',pid=os.getpid(),child_pid=child.pid,command=command,updated_unix=time.time()))
            try:
                code=child.wait()
            except BaseException:
                if child.poll() is None:
                    child.terminate()
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                raise
            if code:
                raise RuntimeError(f"Detector training failed with code {code}; see console and training_status.json")
            if read(output / "training_status.json").get("status") != "complete":
                raise RuntimeError("Training process exited without completion receipt")
            write(status_path, dict(status="complete", finished_unix=time.time(), output=str(output)))
        except BaseException as error:
            write(status_path, dict(status="failed", error=repr(error), traceback=traceback.format_exc(), updated_unix=time.time()))
            raise


def monitor(config):
    output=Path(config['output'])
    while True:
        state=read(output/'training_status.json') if (output/'training_status.json').exists() else {}
        queue=read(output/'queue_status.json') if (output/'queue_status.json').exists() else {}
        print(json.dumps(dict(coordinator=queue,training=state),ensure_ascii=False),flush=True)
        if queue.get('status') in ('failed','complete'):return
        time.sleep(2)


def evaluate_checkpoint(config, weights, device_name, split):
    """Evaluate fixed weights/threshold on one existing validation or test split."""
    prepare(config)
    output=Path(config['output']);manifest_sha=sha256(output/'split_manifest.json')
    checkpoint=torch.load(result_path(weights),map_location='cpu',weights_only=False)
    if checkpoint.get('architecture')!=ARCHITECTURE or checkpoint.get('steps',0)<1:
        raise ValueError('Expected a trained DINOv3 checkpoint')
    threshold=checkpoint.get('validation',{}).get('operating_point',{}).get('threshold')
    if threshold is None:raise ValueError('Checkpoint has no validation-selected operating threshold')
    model=build_model(checkpoint['config'],initialize=False)
    model.load_state_dict(checkpoint['model'],strict=True)
    device=torch.device(device_name);model.to(device)
    records=read(output/f'{split}_data.json')['records']
    result,predictions=evaluate(model,records,config,device,threshold=threshold)
    result.update(weights_sha256=sha256(weights),split=split,split_manifest_sha256=manifest_sha,
        checkpoint_training_manifest_sha256=checkpoint.get('split_manifest_sha256'),
        threshold_source='checkpoint validation only',duplicate_filter='raw detector output; torchvision NMS')
    destination=output/'evaluation'/split
    write(destination/'metrics.json',result);write(destination/'predictions.json',predictions)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT/"configs/dinov3_config.json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--queue", action="store_true", help="Verify current RGB, prepare, train, validate and test")
    mode.add_argument("--train", action="store_true", help="Internal torchrun entry, requires prepared/published data")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--monitor", action="store_true")
    mode.add_argument('--evaluate',action='store_true',help='Evaluate fixed checkpoint without training')
    parser.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--split',choices=['validation','val','test'],default='validation')
    args = parser.parse_args()
    if args.queue:
        coordinator(args.config)
    elif args.train:
        train(read(args.config))
    elif args.monitor:
        monitor(read(args.config))
    elif args.evaluate:
        evaluate_checkpoint(read(args.config),args.weights,args.device,args.split)
    else:
        prepare(read(args.config))


if __name__ == "__main__":
    main()
