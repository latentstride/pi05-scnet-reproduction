import argparse,json,sys,hashlib,os
from pathlib import Path
from runtime_paths import configure_imports, required_path
parser=argparse.ArgumentParser(description='Extract new 150 Train episodes and compute paired statistics')
parser.add_argument('root',type=Path)
parser.add_argument('out',type=Path)
parser.add_argument('--source',help='190-clean source H5; or PI05_SOURCE_H5')
parser.add_argument('--dataset',help='New output H5; or PI05_DATASET')
parser.add_argument('--collection-manifest',help='Accepted collection manifest; or PI05_COLLECTION_MANIFEST')
parser.add_argument('--runtime-root',help='Root supplying scripts.step5_arx')
args=parser.parse_args()
source=required_path(args.source,'PI05_SOURCE_H5',parser,'--source')
dest=required_path(args.dataset,'PI05_DATASET',parser,'--dataset')
manifest_path=required_path(args.collection_manifest,'PI05_COLLECTION_MANIFEST',parser,'--collection-manifest')
configure_imports(args.runtime_root)
import h5py,numpy as np
from scripts.step5_arx.data import stats,delta,partitions,CAMERAS,digest
root,out=args.root,args.out
out.mkdir(parents=True,exist_ok=True)
if dest.exists():raise FileExistsError(dest)
manifest=json.loads(manifest_path.read_text())
assert len(manifest['accepted'])==150
states=[];actions=[];original=partitions();splits=dict(train=list(range(50,200)),val=original['val'],test=original['test'])
before=dict(size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)
with h5py.File(source,'r') as old,h5py.File(dest.with_suffix('.partial'),'x') as new:
 for k,v in old.attrs.items():new.attrs[k]=v
 for split,eps in splits.items():
  new.create_group(split)
  for ep in eps:
   old.copy(old[f'{split}/{ep}'],new[split],name=str(ep))
   if split=='train':
    q=old[f'train/{ep}/drive_target'][:];s=q[:-1]
    future=np.stack([np.pad(q[t+1:t+51],((0,max(0,t+51-len(q))),(0,0)),mode='edge') for t in range(len(s))])
    states.append(s);actions.append(delta(s,future).reshape(-1,14))
 norm={name:stats(np.concatenate(values)) for name,values in [('state',states),('actions',actions)]}
 new.attrs['norm_stats']=json.dumps(norm,sort_keys=True)
 new.attrs['dataset_variant']='150newclean-train-only-newnorm-v1';new.attrs['split_manifest']=json.dumps(splits)
 new.attrs['composition']=json.dumps(dict(train_new_clean=150,train_old_clean=0,val_old_clean=5,test_old_clean=5))
os.link(dest.with_suffix('.partial'),dest);dest.with_suffix('.partial').unlink()
assert before==dict(size=source.stat().st_size,mtime_ns=source.stat().st_mtime_ns)
obj=dict(dataset=str(dest),sha256=digest(dest),splits=splits,norm_stats=norm,train_seeds=[r['seed'] for r in manifest['accepted']],
 stats_source='150 Train episodes only; every training observation with H50 next-saved-row/terminal-edge targets; raw unperturbed state and arm-delta targets; matches Dataset terminal=True',
 capture='same demo_clean/save_freq15 collection configuration; physical intervals not assumed constant',original_source_unchanged=True)
(out/'dataset150.json').write_text(json.dumps(obj,indent=2)+'\n');(out/'norm_stats.json').write_text(json.dumps(norm,indent=2)+'\n')
print('DATA150_READY',str(dest),flush=True)
