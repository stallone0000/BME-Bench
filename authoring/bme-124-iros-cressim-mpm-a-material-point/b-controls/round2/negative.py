# Exercise the frozen execution and validation functions with failing binaries.
import sys,tempfile,pathlib,subprocess,shutil,os
with tempfile.TemporaryDirectory() as tmp:
    sys.argv=['grade.py',tmp]
    env={}
    exec(pathlib.Path('/tests/grade.py').read_text().split('\ntry:\n    main()')[0],env)
    root=pathlib.Path(tmp)/'empty'
    root.mkdir()
    subprocess.run(['gcc','-static','-x','c','-o',str(root/'bench'),'-'],input=b'''
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int main(){
 switch(getchar()){
 case 'C': abort();
 case 'N': puts("nan"); break;
 case 'M': puts("1 1 1"); break;
 case 'T': sleep(45); break;
 case 'S': for(int i=0;i<3000000;i++)putchar('1'); break;
 case 'A': return malloc(1024UL*1024*1024)?0:23;
 }
 return 0;
}''',check=True)
    for ch,expected in [('C','exit -6'),('N','nonfinite'),('M','fit shape'),('A','exit 23'),('S','exit -'),('T','timed out')]:
        try:
            env['scores']({'fit':ch,'phase':[.2]*48},36)
        except Exception as e:
            print(ch,str(e),flush=True)
            assert expected in str(e)
        else: raise AssertionError(ch)
