import hashlib
import importlib.util
from fractions import Fraction
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("batches", ROOT / "batches.py")
batches = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batches)

MEAN = "2.89 .705 3.80 .210 3.95 4.73"
WORST = "3.075 .785 3.90 .217 4.00 4.94"
NAMES = "bits writes reads false peak links".split()
SEED = 490351727

def report(name, values, bounds):
    failures = [k for k,x,y in zip(NAMES,values,map(Fraction,bounds.split())) if x>y]
    print(name, *[f"{float(x):.7f}" for x in values], "fail" if failures else "ok", *failures, flush=True)
    return not failures

def limits():
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_FSIZE,(384<<20,)*2)
    resource.setrlimit(resource.RLIMIT_AS,(2304<<20,)*2)

def grade(work):
    start=time.monotonic()
    (work/"src").mkdir()
    for name in ["scores","main.cpp","engine.hpp","mutate.cpp","hibf_util.cpp"]:
        path=Path("src")/name
        if path.is_symlink() or path.stat().st_size>2**20:
            raise ValueError("source file")
        (work/path).write_bytes(path.read_bytes())
    for line in (ROOT/"immutable.sha256").read_text().splitlines():
        digest,path=line.split()
        if hashlib.sha256((work/path).read_bytes()).hexdigest()!=digest:
            raise ValueError("protected file")
    work.chmod(0o755)
    def run(argv,**kwargs):
        subprocess.run(argv,cwd=work,timeout=100,check=True,preexec_fn=limits,**kwargs)
    for src,out in [(ROOT/"audit.cpp","audit"),("src/main.cpp","screen")]:
        run(["g++","-O3","-std=c++20","-Isrc",str(src),"-o",out])
    ok=True
    metrics=[]
    print("regime",*NAMES,flush=True)
    for i in range(len(batches.CASES)):
        data=batches.generate(i,SEED)
        with (work/"index").open("wb") as fp:
            run(["./screen"],input=data,stdout=fp,user=65534,group=65534,extra_groups=[])
        with (work/"stats").open("wb") as fp:
            run(["./audit","index"],input=data,stdout=fp)
        s,h,r,e,n,b,w,hits,p,l=map(int,(work/"stats").read_text().split())
        values=[Fraction(x,y) for x,y in [(s,n),(h,n),(r,b),(e,b*w),(p*b,n),(l,b)]]
        metrics.append(values)
        print("E B W hits",n,b,w,hits,flush=True)
        ok &= report(i,values,WORST)
    ok &= report("mean",[sum(c)/len(metrics) for c in zip(*metrics)],MEAN)
    print("time_s",round(time.monotonic()-start,2),"peak_child_KiB",resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return ok

with TemporaryDirectory() as d:
    sys.exit(0 if grade(Path(d)) else 1)
