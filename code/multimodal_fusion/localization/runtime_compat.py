"""Narrow, auditable migration of the pre-cache trainer; scientific inputs stay fixed."""
import copy
import json
import os
import re
from pathlib import Path
import shutil
import torch
import distributed_training as distributed
from ..scripts.common import atomic_json, digest, sha_file

LEGACY_IMPLEMENTATION = 'f5453e6558813d603757807d5df3492710e2d577db22ab42035b1019dc406a8c'
SCIENTIFIC_FILES = {
    'model.py': '72e5d3d19688afd438f02300573a7007c899cc7a08ae491275fc0c4f473c9f12',
    'losses.py': '664b752b5a61c83a091cee7856711ef75ad6462beb7d4b36296eae0286982c09',
    'data.py': 'eaed2f6ae08425be13f8e94cf3b8ccb904c8999ca2eecaaa3c1120f731217694',
    'evaluation.py': '9c1ce334ed5d557b76a1fa9bea4522ee3acf1599eaed88b06cf0ef9e4a9d0c85',
}
RUNTIME_KEYS = {'batch_size', 'loader_workers', 'tensor_cache_workers', 'tensor_cache',
                'parallel_mode', 'log_every_batches', 'batch_size_schedule'}


def supported_binding(binding):
    """Only B2 records qualify, including the exact historical peer-list digest."""
    return (isinstance(binding, dict) and binding.get('variant', 'B2') == 'B2'
            and (binding.get('models') == ['B2'] or
                 digest(binding.get('models')) == '93443ac245dbbd3703dd0fd3a26fd638a8540e5ad4e543cb14c7d0dcff75adef'))


def scientific_binding(binding):
    result = copy.deepcopy(binding)
    result.pop('implementation_sha256', None)
    # Read historical B2 provenance without retaining retired peer-model logic.
    # This exact metadata digest is accepted only when B2 remains the variant.
    if (result.get('variant', 'B2') == 'B2' and
            digest(result.get('models')) == '93443ac245dbbd3703dd0fd3a26fd638a8540e5ad4e543cb14c7d0dcff75adef'):
        result['models'] = ['B2']
    result['config'] = {k:v for k,v in result['config'].items() if k not in RUNTIME_KEYS}
    # FusionDataset verifies every consumed file and includes those hashes in
    # source_sha256. Root summaries also contain written/reused counters; their
    # byte hashes are provenance, not a change to those verified input tensors.
    # Keep all source/code/split/profile hashes and require a valid aggregate.
    for dataset in result.get('datasets',{}).values():
        if isinstance(dataset,dict) and re.fullmatch(r'[0-9a-f]{64}',str(dataset.get('source_sha256',''))):
            dataset.pop('query_summary_sha256',None)
            dataset.pop('shared_summary_sha256',None)
            # The reader file also emits human-readable reports. Its exact
            # audited retirement may retain the prior numerical reader identity;
            # unknown recorded/source bytes remain distinct and fail equality.
            reader = Path(__file__).parents[1]/'shared_evidence/run.py'
            actual_reader = sha_file(reader)
            if dataset.get('reader_implementation_sha256') == actual_reader:
                dataset['reader_implementation_sha256'] = distributed.source_identity(reader,actual_reader)
    return result


def equivalent_training_binding(old, new):
    """Resume the same trainer when only summary byte hashes were refreshed."""
    return (supported_binding(old) and supported_binding(new) and
        (old == new or (isinstance(old,dict) and isinstance(new,dict)
        and old.get('implementation_sha256') is not None
        and old.get('implementation_sha256') == new.get('implementation_sha256')
        and old.get('config') == new.get('config')
        and scientific_binding(old) == scientific_binding(new))))


def validate_legacy(old, new):
    if old.get('implementation_sha256') != LEGACY_IMPLEMENTATION:
        raise ValueError('Unrecognized checkpoint implementation; refusing automatic migration')
    for name, expected in SCIENTIFIC_FILES.items():
        if distributed.source_identity(Path(__file__).parent/name) != expected:
            raise ValueError('Scientific code changed; checkpoint migration is not allowed: '+name)
    if scientific_binding(old) != scientific_binding(new):
        raise ValueError('Checkpoint scientific inputs/model/loss/optimizer configuration changed: '+
                         ', '.join(k for k in sorted(set(scientific_binding(old))|set(scientific_binding(new)))
                                   if scientific_binding(old).get(k)!=scientific_binding(new).get(k)))


def resolve_schedule(output, config):
    """Retain the saved optimizer-step budget across an in-progress upgrade."""
    config = dict(config)
    existing = []
    for variant in ('B2',):
        path = Path(output)/variant/'last.pt'
        if path.is_file():
            record = torch.load(path, map_location='cpu', weights_only=False)
            existing.append(record)
    if not existing:
        return config
    scheduled = [r['config']['batch_size_schedule'] for r in existing if r.get('config', {}).get('batch_size_schedule')]
    if scheduled:
        if any(s != scheduled[0] for s in scheduled):
            raise ValueError('B2 batch schedules differ')
        if int(scheduled[0][-1]['batch_size']) != int(config['batch_size']):
            raise ValueError('Resume batch differs from the recorded batch schedule')
        config['batch_size_schedule'] = scheduled[0]
    else:
        old_batches = {r['config']['batch_size'] for r in existing}
        if len(old_batches) != 1:
            raise ValueError('B2 previous batch sizes differ')
        old_batch = old_batches.pop()
        if old_batch != config['batch_size']:
            if any(r['binding'].get('implementation_sha256') != LEGACY_IMPLEMENTATION for r in existing):
                raise ValueError('Only the audited legacy trainer can change batch during automatic migration')
            last_epoch = max(int(r['epoch']) for r in existing)
            config['batch_size_schedule'] = [dict(start_epoch=1,batch_size=old_batch),
                dict(start_epoch=last_epoch+1,batch_size=config['batch_size'])]
    return config


def migrate_checkpoints(output, binding, atomic_save):
    """Called under the localization output lock, before writing the new run config.

    Preserve model/optimizer/history/RNG and the original files. Only the audited
    runtime binding changes. A partial migration can be rerun idempotently.
    """
    root = Path(output)
    pending = []
    recovered = []
    for variant in ('B2',):
        expected = {**binding, 'variant':variant}
        for name in ('best.pt','last.pt'):
            path = root/variant/name
            if not path.is_file():
                continue
            record = torch.load(path,map_location='cpu',weights_only=False)
            if record.get('binding') == expected:
                upgrade = record.get('runtime_upgrade')
                if upgrade and upgrade.get('source_implementation_sha256') == LEGACY_IMPLEMENTATION:
                    original = root/'training_cache'/'checkpoint_migration'/LEGACY_IMPLEMENTATION[:16]/variant/name
                    if not original.is_file() or sha_file(original) != upgrade['source_checkpoint_sha256']:
                        raise ValueError('Migrated checkpoint original backup is missing or changed')
                    recovered.append(dict(file=str(path.relative_to(root)),old_sha256=upgrade['source_checkpoint_sha256'],
                        new_sha256=sha_file(path),backup=str(original)))
                continue
            if record.get('schema') != binding['schema']:
                raise ValueError('Unexpected checkpoint schema')
            if equivalent_training_binding(record['binding'],expected):
                # Keep checkpoint bytes/provenance; newly saved epochs bind the refreshed summaries.
                continue
            validate_legacy(record['binding'], expected)
            if record['config'] != record['binding']['config']:
                raise ValueError('Checkpoint internal config differs from its binding')
            if not 0 < int(record['epoch']) <= int(binding['config']['epochs']):
                raise ValueError('Invalid saved epoch')
            old_sha = sha_file(path)
            old_binding = record['binding']
            record = dict(record, binding=expected, config=binding['config'],
                runtime_upgrade=dict(source_checkpoint_sha256=old_sha,
                    source_binding_sha256=digest(old_binding),
                    source_implementation_sha256=LEGACY_IMPLEMENTATION,
                    completed_epoch=int(record['epoch']),
                    batch_size_schedule=binding['config'].get('batch_size_schedule'),
                    model_optimizer_history_preserved=True))
            pending.append((path,old_sha,record))
    if not pending and not recovered:
        return []
    backup = root/'training_cache'/'checkpoint_migration'/LEGACY_IMPLEMENTATION[:16]
    backup.mkdir(parents=True, exist_ok=True)
    receipt = backup/'migration.json'
    def publish(rows):
        prior = json.loads(receipt.read_text()).get('checkpoints',[]) if receipt.exists() else []
        merged = {row['file']:row for row in [*prior,*rows]}
        atomic_json(receipt,dict(schema='fusion_training_runtime_upgrade_v1',
            target_binding_sha256=digest(binding),checkpoints=list(merged.values()),
            scientific_components_unchanged=True,batch_size_schedule=binding['config'].get('batch_size_schedule')))
    if recovered:publish(recovered)
    records = []
    # Finish validating every checkpoint before the first replacement.
    for path, expected_sha, record in pending:
        if sha_file(path) != expected_sha:
            raise ValueError('Checkpoint changed during migration; training must be stopped')
        relative = path.relative_to(root)
        original = backup/relative
        original.parent.mkdir(parents=True,exist_ok=True)
        if original.exists():
            if sha_file(original) != expected_sha:
                raise ValueError('Original checkpoint backup differs: '+str(original))
        else:
            temporary = original.with_name(original.name+f'.{os.getpid()}.tmp')
            try:
                shutil.copyfile(path,temporary)
                if sha_file(temporary) != expected_sha:
                    raise ValueError('Checkpoint backup SHA mismatch')
                temporary.replace(original)
            finally:
                temporary.unlink(missing_ok=True)
        atomic_save(path,record)
        records.append(dict(file=str(relative),old_sha256=expected_sha,new_sha256=sha_file(path),backup=str(original)))
        publish([*recovered,*records])
    if records:print('[training] 已保留原权重、优化器和历史，从已完成轮次接续；B2采用相同batch调整计划。',flush=True)
    return records
