"""Build with a single instrumentation hook in a generated engine copy."""
import argparse, hashlib, importlib.util, json, subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser()
p.add_argument('--vendor',type=Path,default=HERE.parent/'rftg/vendor/rftg')
p.add_argument('--build',type=Path,default=HERE/'build')
a=p.parse_args(); a.vendor=a.vendor.resolve(); a.build=a.build.resolve(); a.build.mkdir(parents=True,exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=json.loads((HERE.parent/'rftg/upstream_manifest.json').read_text())
for n,h in manifest['upstream_sha256'].items(): assert sha(a.vendor/n)==h,n
spec=importlib.util.spec_from_file_location('released_builder',HERE.parent/'rftg/build.py')
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
engine=(a.vendor/'engine.c').read_text()
anchor='\t/* Note actions selected by players */\n\tnote_actions(g);'
assert engine.count(anchor)==1
engine=engine.replace('int game_round(game *g)\n','extern void r3_after_actions(game *g);\n\nint game_round(game *g)\n',1)
engine=engine.replace(anchor,'\tif (!g->simulation) r3_after_actions(g);\n\n'+anchor,1)
(a.build/'engine_direct.c').write_text(engine)
(a.build/'ai_direct.c').write_text((a.vendor/'ai.c').read_text()+b.ACCESSORS)
command=['gcc','-O2','-std=gnu99','-Wall','-I',str(a.vendor),f'-DRFTGDIR="{a.vendor}"',str(a.build/'engine_direct.c'),str(a.vendor/'init.c'),str(a.build/'ai_direct.c'),str(a.vendor/'net.c'),str(HERE/'rftg_direct.c'),'-lm','-o',str(a.build/'rftg_direct')]
done=subprocess.run(command,capture_output=True,text=True)
(a.build/'compiler.log').write_text(done.stdout+done.stderr);done.check_returncode()
out={'engine_commit':manifest['commit'],'upstream_sha256':manifest['upstream_sha256'],'source_sha256':{n:sha(HERE/n) for n in ['rftg_direct.c','build_direct.py']},'released_harness_sha256':sha(HERE.parent/'rftg/rftg_lab.c'),'generated_engine_sha256':sha(a.build/'engine_direct.c'),'generated_ai_sha256':sha(a.build/'ai_direct.c'),'executable_sha256':sha(a.build/'rftg_direct'),'command':command,'compiler':subprocess.check_output(['gcc','--version'],text=True).splitlines()[0]}
(a.build/'manifest.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'build':str(a.build),'executable_sha256':out['executable_sha256']}))
