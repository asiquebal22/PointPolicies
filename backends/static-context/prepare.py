#!/usr/bin/env python3
"""Prepare a separate static-context experiment from the previous training run.

Preserves its frozen records, splits, point budgets, encoder and optimizer
settings. Copies the audit cache with SQLite backup and reuses frozen text
features. No records, labels, old configurations or old checkpoints are edited.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile

HERE = Path(__file__).resolve().parent


def expand(p):return Path(os.path.abspath(os.path.expandvars(os.path.expanduser(str(p)))))


def read(p):return json.loads(Path(p).read_text())


def write(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temporary=p.with_name(p.name+'.part');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(p)


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def clone_cache(source,destination):
    if destination.exists():return dict(status='existing new-experiment cache retained',path=str(destination))
    if not source.is_file():return dict(status='no source cache; trainer will populate its incremental cache',source=str(source))
    descriptor,temporary=tempfile.mkstemp(prefix='audit_backup_',suffix='.sqlite',dir=destination.parent)
    os.close(descriptor)
    try:
        with sqlite3.connect(source.resolve().as_uri()+'?mode=ro',uri=True,timeout=60) as old:
            with sqlite3.connect(temporary) as new:old.backup(new)
        Path(temporary).replace(destination)
    finally:Path(temporary).unlink(missing_ok=True)
    return dict(status='copied consistent SQLite snapshot; source opened read-only',source=str(source),path=str(destination))


def prepare(args):
    trainer=expand(args.source_trainer)
    if args.source_run:
        source_run=expand(args.source_run);cfg=read(source_run/'config.json')
        source_work=expand(cfg['work_dir'])
    else:
        cfg=read(expand(args.source_config) if args.source_config else trainer/'config.json')
        source_work=expand(cfg['work_dir'])
        pointer=source_work/'latest.json'
        if not pointer.is_file():
            raise FileNotFoundError(f'{pointer} is missing. Use --source-config for the actual training configuration or --source-run for its saved run folder.')
        source_run=expand(read(pointer)['run_dir'])
        cfg=read(source_run/'config.json')
        source_work=expand(cfg['work_dir'])
    manifest=expand(args.manifest) if args.manifest else source_run/'frozen_manifest.json'
    raw=manifest.read_bytes();saved=json.loads(raw);rows=saved['records']
    if not rows or {r['dataset'] for r in rows}!={'droid','molmospaces'}:
        raise ValueError('Expected the existing combined DROID + MolmoSpaces training records')
    if {r['split'] for r in rows}!={'train','validation','test'}:raise ValueError('Missing saved split')
    # The new trainer resolves these paths relative to the source manifest.
    # Freezing happens in its normal audit; there is no replacement manifest.
    text=source_run/'text_features.pt'
    if not text.is_file():raise FileNotFoundError(f'Source frozen text features missing: {text}')
    work=expand(args.work_dir or HERE.parent/'outputs/conditional_trajectory_static_context')
    if work.resolve()==source_work.resolve():raise ValueError('Static experiment needs a separate work directory')
    cfg=dict(cfg)
    cfg.update(work_dir=str(work),manifest=str(manifest),static_scene_assumption=True,
        objective_normalization='preserve_original_dynamic_coefficients',full_audit=False,
        text_features_source=str(text),text_features_source_sha256=sha(text))
    if args.epochs is not None:cfg['epochs']=args.epochs
    if cfg['epochs']<1:raise ValueError('Positive epochs required')
    if args.device:cfg['device']=args.device
    config_path=work/'config.json'
    if config_path.exists() and read(config_path)!=cfg:
        raise ValueError(f'{config_path} belongs to different settings. Preserve that experiment and select a new --work-dir.')
    work.mkdir(parents=True,exist_ok=True)
    cache=clone_cache(source_work/'audit_cache.sqlite',work/'audit_cache.sqlite')
    write(config_path,cfg)
    # Only this separate package's default configuration is updated.
    write(HERE/'config.json',cfg)
    counts=dict(Counter(r['split'] for r in rows));sources=dict(Counter(r['dataset'] for r in rows))
    source=dict(source_run=str(source_run),source_work=str(source_work),source_manifest=str(manifest),
        source_manifest_sha256=hashlib.sha256(raw).hexdigest(),records=len(rows),counts=counts,sources=sources,
        audit_cache=cache,text_features_source=str(text),text_features_sha256=cfg['text_features_source_sha256'],
        labels_rewritten=False,examples_filtered=False,point_budgets_changed=False,full_native_timestamps=True,
        optimized_roles=['object','gripper'],fixed_xyz_roles=['context_object','support_surface'],
        old_run_modified=False,model_weights_initialization='fresh by default; --initialize-from is explicit',
        checkpoint_selection='validation source-balanced object/gripper ADE only')
    write(work/'preparation.json',source)
    print('SOURCE RUN:',source_run,flush=True)
    print('DATA MANIFEST:',manifest,flush=True)
    print('RECORDS:',len(rows),'| splits:',counts,'| sources:',sources,flush=True)
    print('POINT BUDGETS:',{k:cfg.get(k) for k in ['object_points','gripper_points','context_object_points','support_surface_points']},flush=True)
    print('AUDIT CACHE:',cache['status'],flush=True)
    print('TEXT FEATURES: reuse',text,'| no encoder load required',flush=True)
    print('STATIC ASSUMPTION: context/surface XYZ fixed; both remain attention inputs; zero position/visibility loss contributions.',flush=True)
    print('CONFIG:',config_path,flush=True)
    print('START: python',HERE/'run.py','train --device',cfg['device'],flush=True)
    return source


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-trainer',default=str(Path.home()/'robot_dynamics/conditional_trajectory_context'))
    p.add_argument('--source-config',help='Optional actual previous training configuration instead of source-trainer/config.json')
    p.add_argument('--source-run',help='Optional exact previous run folder, containing config.json/frozen_manifest.json/text_features.pt')
    p.add_argument('--manifest',help='Optional explicit replacement source manifest; existing split labels are retained')
    p.add_argument('--work-dir',help='Default separate robot_dynamics/outputs/conditional_trajectory_static_context folder')
    p.add_argument('--epochs',type=int,help='Default preserve the previous run setting')
    p.add_argument('--device',help='Optional GPU override, e.g. cuda:1')
    args=p.parse_args()
    if args.source_config and args.source_run:p.error('Select --source-config or --source-run')
    prepare(args)


if __name__=='__main__':main()
