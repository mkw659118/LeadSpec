"""Export only the dependencies and preverified inputs of the standalone backbone study."""
from pathlib import Path
import ast
import json
import hashlib
from zipfile import ZIP_DEFLATED,ZipFile

base=Path(__file__).resolve().parents[1]
initial=["run_train.py","script/prepare_leadspec_backbones.py","configs/LeadSpecBackbonesConfig.py","exp/exp_leadspec_backbones.py","exp/exp_leadspec_backbone_data.py","exp/exp_leadspec_backbone_report.py","exp/exp_leadspec_backbone_train.py","modules/LeadSpecBackbones.py","baselines/DLinear.py","baselines/PatchTST.py","baselines/iTransformer.py","baselines/FEDformer.py","exp/exp_pgsc6_variants.py"]
include=set()
outside=set()
unresolved=set()
def scan(file):
 file=Path(file).as_posix()
 if file in include:return
 include.add(file)
 tree=ast.parse((base/file).read_text(encoding="utf-8-sig"))
 for stmt in tree.body:
  if isinstance(stmt,ast.Import):parts=[x.name for x in stmt.names]
  elif isinstance(stmt,ast.ImportFrom):parts=[stmt.module or '']
  else:continue
  for part in parts:
   if part.split('.')[0] in ('exp','configs','data_provider','layers','modules','utils','baselines','script'):
    sub=part.replace('.','/')+'.py'
    if (base/sub).is_file():scan(sub)
    else:unresolved.add(part)
   else:outside.add(part.split('.')[0])
for name in initial:scan(name)
for n in list(include):
 if '/' in n:
  f=n.split('/')[0]+'/__init__.py'
  if n.split("/")[0]!="baselines" and (base/f).exists():scan(f)

assert unresolved=={"configs"},unresolved
for f in ("tests/test_leadspec_backbones.py","LeadSpec_Backbones.md",
          "requirements_backbones.txt","script/run_leadspec_backbones.sh"):
    include.add(f)
data=base/'datasets'/'LeadSpecReplay'
manifest=json.loads((data/'manifest.json').read_text(encoding="utf8"))["files"]
if len(manifest)!=42:
    raise ValueError("Use --study-stage prepare first")
for file,expected in manifest.items():
    if Path(file).name!=file or hashlib.sha256((data/file).read_bytes()).hexdigest()!=expected:
        raise ValueError("Bad replay file: "+file)
    include.add('datasets/LeadSpecReplay/'+file)
include.add('datasets/LeadSpecReplay/manifest.json')
prefix="LeadSpec_backbones/"
path=base/"output"/"LeadSpec_backbones_server.zip"
path.parent.mkdir(parents=True,exist_ok=True)
with ZipFile(path,'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
    for f in sorted(include):
        if f.endswith('.sh'):
            z.writestr(prefix+f,(base/f).read_text(encoding="utf8").replace("\r",""))
        else:
            z.write(base/f,prefix+f)
    # The full project's baselines/__init__.py imports an unrelated MCANN model.
    for key in ("configs","baselines","modules","layers","script","utils","data_provider","exp","tests"):
        init=key+"/__init__.py"
        if init not in include:
            z.writestr(prefix+init,"")
with ZipFile(path) as z:
    if z.testzip() is not None:
        raise RuntimeError("Archive integrity check failed")
print(path,path.stat().st_size,"bytes")
