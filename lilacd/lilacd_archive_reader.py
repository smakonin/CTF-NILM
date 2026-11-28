from pathlib import Path
import lzma, os, subprocess, struct, json
import numpy as np
arc = Path(os.environ.get('CTF_DATASETS', Path.home() / 'ai' / 'datasets')) / 'LILACD' / 'LILAC.tar.xz'
streams=[tuple(map(int,l.split('\t')[3:7])) for l in subprocess.check_output(['xz','--robot','-lv',arc],text=True).splitlines() if l.startswith('stream\t')]
def chunks(start):
 with arc.open('rb') as f:
  for c,u,n,size in streams[start:]:
   f.seek(c);b=lzma.decompress(f.read(n));assert len(b)==size;yield b
def headers(b):
 i=0
 while (j:=b.find(b'ustar',i))>=0:
  i=j+5;s=j-257
  if s<0 or s%512:continue
  h=b[s:s+512]
  if len(h)<512:continue
  try:
   if int(h[148:156].strip(b'\0 '),8)!=sum(h[:148])+256+sum(h[156:]):continue
   yield s,h[:100].split(b'\0')[0].decode(),int(h[124:136].strip(b'\0 '),8)
  except (ValueError,UnicodeError):continue
