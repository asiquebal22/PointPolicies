"""Static geometry, gradient, normalization, audit reuse and training integration."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import copy
import json
import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
import torch
from common import load_checkpoint, read_json, sha256, write_json
from context_data import snapshot
from data import JointDataset, audit, collate
from engine import train, evaluate, open_model, initialize_weights
from model import JointForecaster
from objectives import objective
import prepare

def build_example(folder, index, split):
    folder.mkdir()
    path = folder / "tracks.npz"
    image = folder / "initial.png"
    times = np.arange(4, dtype=float) / 5
    xyz = np.ones((4, 4, 3), np.float32)
    xyz[:, :, 0] = np.arange(4)[None] * .02 + times[:, None] * .05
    valid = np.ones((4, 4), bool)
    if index == 2:
        valid[1:, 2:] = False  # A gripper with a valid anchor but no future labels.
    np.savez(path, xyz_m=xyz, valid_3d=valid, times_s=times, video_times_s=times,
        time_valid=np.ones(4, bool), anchor_frame=np.array(0), roles=np.array([0, 0, 1, 1]),
        entity_ids=np.array([0, 0, 1, 1]), point_ids=np.arange(4),
        initial_rgb=np.zeros((4, 3), np.uint8), initial_rgb_valid=np.ones(4, bool),
        visible=valid, visibility_known=valid, instruction=np.array("Place the object in the bowl"),
        units=np.array("meters"), coordinate_frame=np.array("initial_camera_opencv"))
    Image.new("RGB", (32, 32)).save(image)
    return dict(dataset="droid", episode_id=f"episode-{index}", video_id=f"video-{index}",
                split_group=f"group-{index}", split=split, instruction="Place the object in the bowl",
                record=str(path), record_sha256=sha256(path),
                initial_image=str(image), initial_image_sha256=sha256(image))


def add_receipt(dataset, row, roles, has_future=True):
    folder = dataset / "episodes" / row["video_id"]
    folder.mkdir(parents=True)
    path = folder / "augmented.npz"
    with np.load(row["record"]) as base:
        values = dict(base)
    n = len(roles)
    xyz = np.full((4, n, 3), .5, dtype=np.float32)
    xyz[1:] += np.arange(1, 4)[:, None, None] * .02
    valid = np.ones((4, n), bool)
    if not has_future:
        valid[1:] = False
        xyz[1:] = np.nan
    np.savez(path, **values, context_xyz_m=xyz, context_valid_3d=valid, context_visible=valid,
        context_visibility_known=np.ones_like(valid), context_roles=np.array(roles), context_entity_ids=np.arange(n)+2,
        context_point_ids=np.array([f"context:{i}" for i in range(n)]), context_initial_rgb=np.zeros((n, 3), np.uint8),
        context_initial_rgb_valid=np.ones(n, bool), context_anchor_frame=values["anchor_frame"],
        context_video_times_s=values["video_times_s"], context_units=values["units"],
        context_coordinate_frame=values["coordinate_frame"], context_schema=np.array("observed_context_3d_v1"))
    augmented = dict(row, original_record=row["record"], original_record_sha256=row["record_sha256"],
        record=str(path), record_sha256=sha256(path), provenance=str(folder/"provenance.json"),
        provenance_sha256="fixture", augmentation_status="complete", context_schema="observed_context_3d_v1")
    write_json(folder/"complete.json", dict(identity="fixture", row=augmented))


class StaticContextTests(unittest.TestCase):
    def setUp(self):
        temporary=TemporaryDirectory();self.addCleanup(temporary.cleanup);self.root=Path(temporary.name)
        self.rows=[build_example(self.root/f'clip{i}',i,s) for i,s in enumerate(['train','train','train','validation','test'])]
        self.rows[0]['dataset']='molmospaces'
        write_json(self.root/'base.json',dict(records=self.rows));dataset=self.root/'augmentations'
        write_json(self.root/'latest.json',dict(dataset_dir=str(dataset),configuration=str(self.root/'generation.json')))
        write_json(self.root/'generation.json',dict(identity='fixture'))
        add_receipt(dataset,self.rows[1],['support_surface'])
        add_receipt(dataset,self.rows[2],['object'],False)
        add_receipt(dataset,self.rows[3],['object','support_surface'])
        add_receipt(dataset,self.rows[4],['object'])
        self.manifest=self.root/'mixed.json';snapshot(self.root/'base.json',self.root,self.manifest)
        self.cfg=read_json(Path(__file__).with_name('config.json'))
        self.cfg.update(manifest=str(self.manifest),work_dir=str(self.root/'work'),device='cpu',min_free_gib=0,
                        image_size=32,epochs=1,batch_size=3,cpu_threads=1,loader_workers=0,full_audit=False)
        self.cfg.pop('text_features_source',None);self.cfg.pop('text_features_source_sha256',None)
        self.cfg['model']=dict(width=16,heads=2,spatial_layers=1,temporal_layers=1,patch_size=16,dropout=0.)
        self.features={self.rows[0]['instruction']:torch.ones(4)};torch.set_num_threads(1)

    def batch(self):
        rows,report=audit(self.manifest,self.cfg,self.root/'audit.json')
        dataset=JointDataset(rows,None,self.cfg,self.features)
        return collate([dataset[i] for i in range(len(dataset))]),report

    def test_static_outputs_are_exact_and_context_still_conditions_dynamic_motion(self):
        batch,report=self.batch();inputs=batch['inputs'];inputs['initial_xyz']=inputs['initial_xyz'].clone().requires_grad_()
        model=JointForecaster(self.cfg['model'],4,report['train_only_role_rms_m']).eval()
        torch.manual_seed(7)
        with torch.no_grad():
            for head in model.heads[:2]:head.weight.normal_(0,.05)
            # Even imported nonzero old static-head weights cannot cause drift.
            for head in model.heads[2:]:head.weight.fill_(100);head.bias.fill_(100)
        output=model(inputs);fixed=(inputs['roles']>=2)&inputs['point_mask']
        expand_fixed=fixed[:,None].expand_as(output['xyz_m'][...,0])
        expected=inputs['initial_xyz'][:,None].expand_as(output['xyz_m'])
        torch.testing.assert_close(output['xyz_m'][expand_fixed],expected[expand_fixed],rtol=0,atol=0)
        self.assertTrue((output['visibility_logits'][expand_fixed]==0).all())
        changed=dict(inputs);changed['initial_xyz']=inputs['initial_xyz'].detach().clone();changed['initial_xyz'][fixed]+=.1
        second=model(changed);dynamic=(inputs['roles']<2)&inputs['point_mask'];select=dynamic[:,None].expand_as(output['xyz_m'][...,0])
        self.assertGreater(float((second['xyz_m'][select]-output['xyz_m'][select]).detach().abs().max()),1e-7)
        loss,_=objective(output,inputs,batch['targets'],model.role_scales,.05);loss.backward()
        self.assertGreater(float(inputs['initial_xyz'].grad[fixed].abs().sum()),0)
        self.assertGreater(float(model.role.weight.grad[2:].abs().sum()),0)
        self.assertTrue(all(not p.requires_grad and p.grad is None for h in model.heads[2:] for p in h.parameters()))
        self.assertGreater(float(model.heads[0].weight.grad.abs().sum()),0)

    def test_zero_static_loss_and_unchanged_original_dynamic_gradient_coefficients(self):
        xyz=torch.ones(1,2,4,3,requires_grad=True);logits=torch.zeros(1,2,4,requires_grad=True)
        inputs=dict(roles=torch.tensor([[0,1,2,3]]),time_mask=torch.ones(1,2,dtype=torch.bool),point_mask=torch.ones(1,4,dtype=torch.bool))
        targets=dict(xyz_m=torch.zeros_like(xyz),valid_3d=torch.ones(1,2,4,dtype=torch.bool),visible=torch.zeros(1,2,4,dtype=torch.bool),visibility_known=torch.ones(1,2,4,dtype=torch.bool))
        output=dict(xyz_m=xyz,visibility_logits=logits);scales=torch.ones(4)
        loss,details=objective(output,inputs,targets,scales,.05)
        self.assertAlmostEqual(float(loss.detach()),1.5+.05*float(torch.log(torch.tensor(2.)))/2,places=6)
        first=torch.autograd.grad(loss,(xyz,logits),retain_graph=True)
        baseline=((xyz-targets['xyz_m']).square().sum(-1)).mean()+.05*torch.nn.functional.binary_cross_entropy_with_logits(logits,targets['visible'].float())
        previous=torch.autograd.grad(baseline,(xyz,logits),retain_graph=True)
        for actual,old in zip(first,previous):torch.testing.assert_close(actual[:,:,:2],old[:,:,:2])
        self.assertEqual(float(first[0][:,:,2:].abs().sum()),0)
        self.assertEqual(float(first[1][:,:,2:].abs().sum()),0)
        altered={k:v.clone() for k,v in targets.items()};altered['xyz_m'][:,:,2:]=100000;altered['visible'][:,:,2:]=True
        changed,_=objective(output,inputs,altered,scales,.05);torch.testing.assert_close(loss,changed)
        self.assertAlmostEqual(sum(v['total_contribution'] for v in details['roles'].values()),details['total'],places=6)
        for name in ['context_object','support_surface']:self.assertEqual(details['roles'][name]['total_contribution'],0)

    def test_partial_coverage_and_source_labels_are_retained(self):
        batch,report=self.batch()
        self.assertEqual(report['records'],5);self.assertTrue(report['no_examples_filtered'])
        self.assertEqual(report['coverage_by_split']['train']['original_only'],2)
        self.assertEqual(batch['samples'][2]['inputs']['roles'].tolist(),[0,0,1,1,2])
        self.assertFalse(batch['samples'][2]['targets']['valid_3d'][:,-1].any())
        model=JointForecaster(self.cfg['model'],4,report['train_only_role_rms_m']);output=model(batch['inputs'])
        loss,_=objective(output,batch['inputs'],batch['targets'],model.role_scales,.05)
        batch['targets']['xyz_m'][~batch['targets']['valid_3d']]=torch.nan
        masked,_=objective(output,batch['inputs'],batch['targets'],model.role_scales,.05)
        torch.testing.assert_close(loss,masked);masked.backward()
        self.assertTrue(all(p.grad is None or p.grad.isfinite().all() for p in model.parameters()))

    def test_native_training_checkpoint_evaluation_prediction_and_resume(self):
        source_rows=read_json(self.manifest)['records'];before={r['record']:sha256(r['record']) for r in source_rows}
        with patch('engine.cached_text',return_value=self.features):run=train(self.cfg)
        saved=load_checkpoint(run/'best.pt');self.assertEqual(saved['schema'],3);self.assertEqual(saved['selection_roles'],['object','gripper'])
        history=read_json(run/'history/epoch_00001.json')
        for name in ['context_object','support_surface']:
            self.assertEqual(history['train_loss_details']['roles'][name]['total_contribution'],0)
            self.assertEqual(history['validation']['loss']['roles'][name]['total_contribution'],0)
        summary=evaluate(run/'best.pt','test','cpu')
        self.assertAlmostEqual(summary['roles']['context_object']['ade_mm'],summary['roles']['context_object']['stationary_ade_mm'],places=8)
        self.assertEqual(summary['checkpoint_selection_roles'],['object','gripper'])
        from predict import predict
        args=SimpleNamespace(checkpoint=str(run/'best.pt'),device='cpu',instruction=None,input=None,
            image=None,duration=None,fps=None,manifest=None,split='test',index=0,output=str(self.root/'prediction'),overlay=False)
        with patch('visualize.plot3d'):folder=predict(args)
        with np.load(folder/'prediction.npz') as z:
            use=z['roles']>=2;np.testing.assert_array_equal(z['xyz_m'][:,use],np.broadcast_to(z['initial_xyz'][None,use],z['xyz_m'][:,use].shape))
        self.assertEqual(train(self.cfg,run/'last.pt'),run.resolve())
        self.assertEqual(before,{r['record']:sha256(r['record']) for r in source_rows})
        with self.assertRaisesRegex(ValueError,'object and gripper'):
            from engine import evaluate_model
            evaluate_model(None,None,self.cfg,None,['object','gripper','support_surface'])

    def test_prepare_reuses_audit_and_text_with_source_files_unchanged(self):
        _,audit_report=audit(self.manifest,self.cfg,self.root/'source_audit.json')
        old_work=Path(self.cfg['work_dir']);old_run=old_work/'runs/previous';old_run.mkdir(parents=True)
        trainer=self.root/'old_trainer';trainer.mkdir();write_json(trainer/'config.json',self.cfg)
        write_json(old_work/'latest.json',dict(run_dir=str(old_run)));write_json(old_run/'config.json',self.cfg)
        write_json(old_run/'frozen_manifest.json',dict(records=read_json(self.manifest)['records']))
        torch.save(self.features,old_run/'text_features.pt')
        original_hashes={str(p):sha256(p) for p in [trainer/'config.json',old_run/'config.json',old_run/'frozen_manifest.json',old_run/'text_features.pt']}
        package=self.root/'new_package';package.mkdir();new_work=self.root/'static_work'
        args=SimpleNamespace(source_trainer=str(trainer),source_config=None,source_run=None,manifest=None,work_dir=str(new_work),epochs=None,device=None)
        with patch.object(prepare,'HERE',package):info=prepare.prepare(args)
        self.assertEqual(info['records'],5);cfg=read_json(new_work/'config.json')
        _,report=audit(cfg['manifest'],cfg,new_work/'audit.json')
        self.assertEqual(report['cache']['reused_records'],5);self.assertEqual(report['cache']['validated_records'],0)
        with patch('engine.cached_text',side_effect=AssertionError('Should reuse saved text features')):run=train(cfg)
        saved=load_checkpoint(run/'best.pt');self.assertEqual(saved['selection_roles'],['object','gripper'])
        self.assertEqual(original_hashes,{p:sha256(p) for p in original_hashes})

    def test_explicit_old_weight_initialization_and_schema_guard(self):
        _,report=self.batch();scales=report['train_only_role_rms_m'];model=JointForecaster(self.cfg['model'],4,scales)
        with torch.no_grad():model.heads[0].weight.fill_(.02);model.heads[2].weight.fill_(.5)
        checkpoint=self.root/'old.pt';torch.save(dict(schema=2,config=self.cfg,model=model.state_dict(),text_dim=4,role_scales=scales,next_epoch=20),checkpoint)
        new=JointForecaster(self.cfg['model'],4,scales);info=initialize_weights(new,checkpoint,self.cfg,scales)
        torch.testing.assert_close(new.heads[0].weight,model.heads[0].weight);self.assertFalse(new.heads[2].weight.requires_grad)
        self.assertFalse(info['optimizer_and_validation_score_imported'])
        with self.assertRaisesRegex(ValueError,'static-context trainer'):open_model(checkpoint,'cpu')
        with self.assertRaisesRegex(ValueError,'Resume requires'):train(self.cfg,resume=checkpoint)

    def test_terminal_launcher_uses_saved_features_and_resumes(self):
        text=self.root/'previous_text.pt';torch.save(self.features,text)
        cfg=dict(self.cfg,text_features_source=str(text),text_features_source_sha256=sha256(text))
        path=self.root/'cli_config.json';write_json(path,cfg)
        base=[sys.executable,str(Path(__file__).with_name('run.py'))]
        def call(command,*extra):
            result=subprocess.run([*base,command,'--config',str(path),'--python',sys.executable,'--device','cpu',*extra],capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stdout+'\n'+result.stderr)
            return result.stdout
        self.assertIn('Reusing existing frozen instruction features',call('train'))
        self.assertIn('Loading the run',call('train','--resume','latest'))
        call('evaluate','--split','test')
        self.assertIn('video-4',call('list','--split','test'))


if __name__=='__main__':unittest.main()

