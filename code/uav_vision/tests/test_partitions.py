"""Fixed visual 800/200 partition and two-way depth training without TEST."""
from contextlib import ExitStack
from types import SimpleNamespace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
from uav_vision.scripts import partitions,train,workflow,visual_stages,dinov3_training
from uav_vision.scripts.features import atomic_json,inventory
from uav_vision.scripts.dinov3_detector import sha256,ARCHITECTURE


class PartitionTests(unittest.TestCase):
    def fixture(self,root):
        names=[f'episode_{i:06d}' for i in range(1,1001)];data=root/'data';data.mkdir()
        protocol=dict(episodes={n:dict(frames=1) for n in names},splits=dict(train=names[:700],val=names[700:850],test=names[850:]))
        atomic_json(data/'protocol.json',protocol)
        file=root/'split.json';saved=dict(schema='sequential_episode_800_200_v1',capture_protocol_sha256=sha256(data/'protocol.json'),splits=dict(train=names[:800],validation=names[800:]))
        atomic_json(file,saved);return data,protocol,file,saved

    def test_order_coverage_and_immutable_capture_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            data,protocol,file,saved=self.fixture(Path(tmp));before=(data/'protocol.json').read_bytes()
            got=partitions.read_splits(data,protocol,dict(split_manifest=str(file)))
            self.assertEqual(set(got),{'train','validation'});self.assertEqual(len(got['train']),800)
            self.assertEqual(got['train'][-1],'episode_000800');self.assertEqual(got['validation'][0],'episode_000801')
            self.assertFalse(set(got['train'])&set(got['validation']));self.assertEqual(before,(data/'protocol.json').read_bytes())
            saved['splits']['validation'][0]='episode_000001';atomic_json(file,saved)
            with self.assertRaisesRegex(ValueError,'first 800'):partitions.read_splits(data,protocol,dict(split_manifest=str(file)))

    def test_legacy_detector_is_rejected_and_correct_binding_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data,protocol,file,_=self.fixture(root);weights=root/'best.pt'
            saved=dict(architecture=ARCHITECTURE,steps=1,model=dict(weight=torch.zeros(1)),config=dict(data_root=str(data),split_manifest=str(file)))
            torch.save(saved,weights);self.assertEqual(visual_stages.detector_status(weights)['status'],'pending')
            saved['training_partition_sha256']=partitions.identity(data,saved['config']);torch.save(saved,weights)
            self.assertEqual(visual_stages.detector_status(weights)['status'],'complete')

    def test_feature_inventory_uses_new_partition_without_rewriting_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data,protocol,file,saved=self.fixture(root)
            atomic_json(data/'dataset.json',dict(protocol_sha256=sha256(data/'protocol.json')));atomic_json(data/'splits.json',protocol['splits'])
            weights=root/'weights.pt';weights.write_bytes(b'frozen')
            config=dict(data_root=str(data),split_manifest=str(file),detector_weights=str(weights),confidence=.8,match_iou=.5)
            _,_,splits,binding=inventory(config)
            self.assertEqual(splits,saved['splits']);self.assertEqual(binding['splits'],saved['splits'])

    def test_detector_prepare_exports_only_train_and_validation(self):
        from PIL import Image
        import io
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data,protocol,file,saved=self.fixture(root);indexed=[]
            buffer=io.BytesIO();Image.new('RGB',(16,16),'white').save(buffer,format='PNG');rgb_bytes=buffer.getvalue()
            for name,entry in protocol['episodes'].items():
                folder=data/name;(folder/'rgb').mkdir(parents=True)
                source=folder/'rgb/frame_00000.png';source.write_bytes(rgb_bytes);st=source.stat()
                atomic_json(folder/'metadata.json',dict(status='complete',frame_count=1,resolution=[16,16],scenario_spec=dict(scene_family_id=name)))
                (folder/'frames.jsonl').write_text(json.dumps(dict(frame_idx=0,phase='approach',rgb_path='rgb/frame_00000.png',group=dict(bboxes_xywh=[[1,1,4,4]])))+'\n')
                entry.update(files={n:sha256(folder/n) for n in ('metadata.json','frames.jsonl')},rgb=[dict(path='rgb/frame_00000.png',device=st.st_dev,inode=st.st_ino,size=st.st_size,mtime_ns=st.st_mtime_ns)])
                indexed.append(dict(episode_id=name,frames=1))
            protocol.update(schema='optical_center_dataset_v1',counts=dict(episodes=1000,frames=1000));atomic_json(data/'protocol.json',protocol)
            saved['capture_protocol_sha256']=sha256(data/'protocol.json');atomic_json(file,saved)
            atomic_json(data/'dataset.json',dict(protocol_sha256=sha256(data/'protocol.json'),counts=protocol['counts'],episodes=indexed));atomic_json(data/'splits.json',protocol['splits'])
            config=dict(data_root=str(data),split_manifest=str(file),output=str(root/'detector'),expected_episodes=1000,seed=1)
            summary=dinov3_training.prepare(config)
            self.assertEqual({k:v['episodes'] for k,v in summary.items()},{'train':800,'validation':200})
            self.assertFalse((root/'detector/test_data.json').exists());self.assertFalse((root/'detector/val_data.json').exists())
            records=json.loads((root/'detector/validation_data.json').read_text())['records']
            self.assertEqual(records[0]['episode_id'],'episode_000801');self.assertEqual(records[-1]['episode_id'],'episode_001000')

    def test_depth_two_way_training_saves_validation_only_and_reuses_checkpoint(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'features';cache.mkdir()
            config=json.loads((Path(train.__file__).parents[1]/'configs/depth.json').read_text())
            config.update(output=str(root/'out'),epochs=1,batch_per_gpu=4)
            config_file=root/'depth.json';atomic_json(config_file,config)
            splits=dict(train=['episode_000001'],validation=['episode_000801'])
            for name in [n for ns in splits.values() for n in ns]:
                torch.save(dict(roi=torch.ones(4,1024),geometry=torch.ones(4,12),origins=torch.zeros(4,3),directions=torch.tensor([[1.,0.,0.]]).repeat(4,1),
                    rho=torch.full((4,),30.),positions=torch.tensor([[30.,0.,0.]]).repeat(4,1),matched=torch.ones(4,dtype=torch.bool),
                    records=[dict(episode=name,frame_index=0,detection_id=i) for i in range(4)],counts=dict(frames=1,gt=4,detected=4,matched=4,false_positives=0,missed=0)),cache/f'{name}.pt')
            args=SimpleNamespace(config=config_file,output=None,epochs=None,batch_per_gpu=None,detector_weights=None,max_episodes_per_split=None,device='cpu',extract_only=False)
            with patch.object(train,'prepare_cache',return_value=(cache,splits,'two-way-fixture')),patch.object(train,'sha256',return_value='frozen-detector'):
                train.run(args);before=(root/'out/last.pt').read_bytes();train.run(args)
            output=root/'out';self.assertEqual(before,(output/'last.pt').read_bytes())
            self.assertTrue((output/'validation_predictions.jsonl').is_file());self.assertFalse((output/'test_predictions.jsonl').exists())
            self.assertNotIn('test',json.loads((output/'metrics.json').read_text()))
            self.assertEqual(torch.load(output/'best.pt',weights_only=False)['training_splits'],splits)
