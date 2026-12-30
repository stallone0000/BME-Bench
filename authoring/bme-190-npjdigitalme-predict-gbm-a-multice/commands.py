import json,glob,os
def session():
 for i,l in enumerate(open(glob.glob(os.environ['j']+'/agent/sessions/**/*.jsonl',recursive=True)[0])):
  d=json.loads(l)['payload']
  if d.get('type')=='custom_tool_call':
   yield i,d['input']
if __name__=='__main__':
 for i,c in session():
  print(i,len(c),c[:112])
