from pathlib import Path
import textwrap
p=Path("worker.py")
s=p.read_text()
def part(a,b): return s[s.index(a):s.index(b,s.index(a))]
helpers=part('def snapshot_encoder','def membership_matrix')
setup=part('        cand_tok_mod,','        # 1. Smoke')
setup=textwrap.dedent(setup).replace('args.cand_dir','sys.argv[1]').replace('prev=None):','prev=None):\n    if prev is not None:\n        prev = cand_mod_mod.History(*prev)')
s0='''"""Persistent compiler process. Only the current request crosses the pipe."""
import json
import os
import pickle
import resource
import sys

import torch

reply = os.fdopen(os.dup(1), "w")
os.dup2(2, 1)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def add_case(family, name, passed, detail=""):
    if not passed:
        raise ValueError(f"{name}: {detail}")


'''
Path('planner.py').write_text(s0+part('def load_isolated_package','def membership_matrix')+
part('def copy_history','@torch.no_grad()')+setup+'''
while True:
    try:
        request = pickle.load(sys.stdin.buffer)
    except EOFError:
        break
    try:
        spec, epoch, rows = request
        ids, bias, ok = call_and_check(spec, "plan", "compiler", epoch, rows)
        answer = [ids.tolist(), bias.tolist()]
    except Exception as exc:
        answer = f"{type(exc).__name__}: {exc}"[:512]
    print(json.dumps(answer, allow_nan=False), file=reply, flush=True)
''')
s=s.replace(helpers,'').replace(part('def copy_history','@torch.no_grad()'),'')
s=s.replace('import traceback','import traceback\nimport pickle\nimport subprocess')
s=s.replace(part('        cand_tok_mod,','        # 1. Smoke'),'''        proc = subprocess.Popen(
            [sys.executable, "-I", "-B", os.path.join(TESTS_DIR, "planner.py"), args.cand_dir],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )

        def call_and_check(spec, label, family, epoch=0, prev=None):
            # Only the trusted driver serializes requests. Results are numeric JSON.
            history = None if prev is None else tuple(vars(prev).values())
            pickle.dump((spec, epoch, history), proc.stdin, protocol=5)
            proc.stdin.flush()
            answer = json.loads(proc.stdout.readline(65536))
            if isinstance(answer, str):
                raise ValueError(f"{label}: {answer}")
            ids = torch.tensor(answer[0])
            bias = torch.tensor(answer[1], dtype=torch.float64)
            ok, detail = validate_plan_output((ids, bias), len(ref_tokenizer.tokenize(spec['dna'])[1]), spec['capacity'])
            if not ok:
                raise ValueError(f"{label}: {detail}")
            return ids, bias, True

''').replace('        # 5. Peak','''        proc.stdin.close()
        if proc.wait(timeout=10):
            raise RuntimeError("compiler failed during shutdown")
        # 5. Peak''').replace('    except Exception as exc:\n        tb', '''    except Exception as exc:
        if 'proc' in locals() and proc.poll() is None:
            proc.kill()
            proc.wait()
        tb''')
s=s.replace('def membership_matrix',helpers[helpers.index('def validate_plan_output'):]+'def membership_matrix')
p.write_text(s)
