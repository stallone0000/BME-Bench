from pathlib import Path
import os
p=Path(os.environ['T'])/'tests/judge.py'
s=Path('development/r4/original_judge.py').read_text()
s=s.replace('signal,struct,subprocess,sys','signal,struct,sys')
s=s.replace('from pathlib import Path', '''from pathlib import Path
import multiprocessing as mp


def run_worker(reader, writer):
    # The clean fork server preloads only numerical libraries. Each child
    # imports the submitted modules after acquiring its own anonymous pipes.
    import runpy
    os.setsid()
    os.chdir('/workspace')
    os.dup2(reader.fileno(), 0)
    os.dup2(writer.fileno(), 1)
    reader.close()
    writer.close()
    sys.stdin = open(0, 'r', closefd=False)
    sys.path[:] = [p for p in sys.path if p and p != '/tests']
    runpy.run_path('/tests/worker.py', run_name='__main__')


if __name__ != '__main__':
    # No verifier imports or session data in worker bootstrap.
    pass
else:''')
s=s.replace("        proc=subprocess.Popen([sys.executable,'-I','/tests/worker.py'],cwd='/workspace',stdin=-1,stdout=-1,start_new_session=True)",'''        reader, sender = ctx.Pipe(duplex=False)
        receiver, writer = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=run_worker, args=(reader, writer))
        proc.start()
        reader.close()
        writer.close()
        send = open(sender.fileno(), 'wb', closefd=False)
        recv = open(receiver.fileno(), 'rb', closefd=False)''')
s=s.replace('proc.stdin','send').replace('proc.stdout','recv').replace("        check(recv.read(1)==b'' and proc.wait()==0,'exit')","""        sender.close()
        check(recv.read(1)==b'', 'trailing output')
        proc.join()
        check(proc.exitcode == 0, 'exit')""").replace('if proc is not None and proc.poll() is None:', 'if proc is not None and proc.is_alive():').replace('            os.killpg(proc.pid,signal.SIGKILL)\n            proc.wait()', '''            proc.kill()
            proc.join()''')
s=s.replace('    source()\n    with','''    source()
    mp.set_forkserver_preload(['torch', 'numpy'])
    ctx = mp.get_context('forkserver')
    with''')
s=s.replace("if __name__ != '__main__':\n    # No verifier imports or session data in worker bootstrap.\n    pass\nelse:", "if __name__ == '__main__':")
a,b=s.split('from phantom import')
# Move library initialization into main as well.
a=a.replace('import numpy as np,torch\n','')
s=a+'import numpy as np,torch\nfrom phantom import'+b
a,b=s.split("if __name__ == '__main__':\n")
from textwrap import indent
p.write_text(a+"if __name__ == '__main__':\n"+indent(b,'    '))
