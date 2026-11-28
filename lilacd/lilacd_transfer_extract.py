from lilacd_archive_reader import *
import tarfile,sys,re
root=Path(__file__).resolve().parent/'lilacd_transfer'
root.mkdir(exist_ok=True)
class Reader:
 def __init__(self,k):
  self.it=chunks(k)
  while True:
   self.b=next(self.it);h=list(headers(self.b))
   if h:break
  self.i=h[0][0]
 def read(self,n):
  out=bytearray()
  while len(out)<n:
   if self.i==len(self.b):self.b=next(self.it);self.i=0
   end=min(len(self.b),self.i+n-len(out));out.extend(self.b[self.i:end]);self.i=end
  return bytes(out)
def convert(f,length):
 pos=0;active=[];labels=None
 while pos<length:
  sig,flags,ver,full,meta=struct.unpack('<4sIIQQ',f.read(28));assert sig==b'TDSm' and not flags&0x20
  head=f.read(meta);size=min(full,length-pos-28)-meta;raw=f.read(size);pos+=28+meta+size
  if b"/'data'/'I1'" in head:
   assert list(sorted(range(6),key=lambda i:head.index(("/'data'/'"+('I1','U1','I2','U2','I3','U3')[i]+"'").encode())))==list(range(6))
   if b'wf_increment' in head:
    key=b'wf_increment'+struct.pack('<I',10);assert np.isclose(struct.unpack_from('<d',head,head.index(key)+len(key))[0],1/50000)
   a=np.frombuffer(raw,'<f8').reshape(6,-1);assert a.shape[1]%5000==0
   w=a.reshape(6,-1,5000);active.extend((w[::2]*w[1::2]).mean(axis=2).sum(axis=0))
  if b'measurement' in head.lower() and size:
   off=np.frombuffer(raw[:size//4*4],'<u4');c=next(i for i in range(1,len(off)+1) if int(off[i-1])+4*i==size)
   labels=[raw[4*c+int(l):4*c+int(r)].decode('utf8',errors='replace') for l,r in zip([0,*off[:c-1]],off[:c])]
 return active,labels
tag,k,limit=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
with tarfile.open(fileobj=Reader(k),mode='r|',bufsize=1024*1024) as arc:
 for i,e in enumerate(arc):
  if i>=limit:break
  assert e.name.startswith(tag+'_measurements/')
  try:
   p,l=convert(arc.extractfile(e),e.size)
   np.savez_compressed(root/f'{tag}_{k}_{i:03}.npz',name=e.name,p=p,labels=json.dumps(l))
  except (ValueError,AssertionError,StopIteration) as ex:print(e.name,repr(ex),flush=True)
