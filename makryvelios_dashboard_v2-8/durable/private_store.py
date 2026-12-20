"""Encrypted, incremental, single-run checkpoints in a dedicated PRIVATE GitHub repo.
No solver or Streamlit imports. Only ciphertext and opaque keyed object IDs leave the host.
The manifest is advanced last, using GitHub compare-and-swap; conflicts fail closed.
"""
from __future__ import annotations
import base64, hashlib, hmac, io, json, os, re, urllib.error, urllib.parse, urllib.request, zipfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

CHUNK = 512 * 1024
MAX_TOTAL = 1024 * 1024 * 1024
POINTER = 'checkpoint/latest.enc'
REPO_NAME = 'makryvelios-research-checkpoints'
class StorageError(RuntimeError): pass
class Conflict(StorageError): pass
class Missing(StorageError): pass

class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs): return None

class GitHubPrivateRepo:
    def __init__(self, repo: str, token: str):
        if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9-]{0,38}/'+REPO_NAME,repo):
            raise StorageError('Use only the dedicated checkpoint repository.')
        if not isinstance(token,str) or not token.startswith('github_pat_'):
            raise StorageError('Configure a fine-grained GitHub token in Streamlit Secrets.')
        self.repo,self._token=repo,token
        self._opener=urllib.request.build_opener(_NoRedirect())
        self.branch=None
        self.assert_private()
    def _request(self, method, suffix, payload=None, raw=False):
        url='https://api.github.com/repos/'+self.repo+suffix
        data=None if payload is None else json.dumps(payload,separators=(',',':')).encode('utf-8')
        req=urllib.request.Request(url,data=data,method=method,headers={
            'Authorization':'Bearer '+self._token,'Accept':'application/vnd.github.raw+json' if raw else 'application/vnd.github+json',
            'X-GitHub-Api-Version':'2022-11-28','User-Agent':'Makryvelios-Workbench-Durable','Content-Type':'application/json'})
        try:
            with self._opener.open(req,timeout=60) as res:
                value=res.read(16 * 1024 * 1024+1)
                if len(value)>16*1024*1024: raise StorageError('Storage response too large.')
                return value if raw else json.loads(value)
        except urllib.error.HTTPError as e:
            # Never include server bodies, URLs, credentials or private inputs in errors.
            if e.code==404: raise Missing('Checkpoint object not found.') from None
            if e.code in (409,422): raise Conflict('Checkpoint update conflict.') from None
            raise StorageError(f'GitHub storage rejected request (HTTP {e.code}); stopped safely.') from None
        except (OSError,ValueError) as e:
            raise StorageError('GitHub storage request failed; stopped safely.') from None
    def assert_private(self):
        r=self._request('GET','')
        if r.get('private') is not True or r.get('visibility')!='private' or r.get('full_name','').lower()!=self.repo.lower() or r.get('archived'):
            raise StorageError('Refusing to store research data outside the dedicated private repository.')
        branch=r.get('default_branch')
        if not isinstance(branch,str) or not branch: raise StorageError('Initialise the private repository with a README.')
        if self.branch is not None and branch!=self.branch: raise Conflict('Storage branch changed.')
        self.branch=branch
    def _url(self,path,ref=False):
        return '/contents/'+urllib.parse.quote(path,safe='/')+('?ref='+urllib.parse.quote(self.branch,safe='') if ref else '')
    def get(self,path):
        meta=self._request('GET',self._url(path,True))
        if meta.get('type')!='file' or meta.get('encoding')!='base64': raise StorageError('Unsupported checkpoint object.')
        return base64.b64decode(meta['content']),meta['sha']
    def get_blob(self,path): return self._request('GET',self._url(path,True),raw=True)
    def put(self,path,data,sha=None):
        body={'message':'Encrypted research checkpoint update','content':base64.b64encode(data).decode('ascii'),'branch':self.branch}
        if sha is not None: body['sha']=sha
        r=self._request('PUT',self._url(path),body)
        return r['content']['sha']

class EncryptedCheckpointStore:
    def __init__(self, backend, key_hex):
        if not isinstance(key_hex,str) or re.fullmatch(r'[a-fA-F0-9]{64}',key_hex) is None:
            raise StorageError('Configure a distinct 256-bit checkpoint encryption key in Streamlit Secrets.')
        key=bytes.fromhex(key_hex); self.backend=backend
        self._cipher=AESGCM(hmac.digest(key,b'workbench-checkpoint-aes-v1','sha256'))
        self._idkey=hmac.digest(key,b'workbench-checkpoint-object-v1','sha256')
        self._sha=None; self._manifest=None
    def _seal(self,path,raw):
        nonce=os.urandom(12)
        return b'MKR1'+nonce+self._cipher.encrypt(nonce,raw,path.encode('ascii'))
    def _open(self,path,raw):
        if not raw.startswith(b'MKR1') or len(raw)<32: raise StorageError('Invalid encrypted checkpoint object.')
        try: return self._cipher.decrypt(raw[4:16],raw[16:],path.encode('ascii'))
        except Exception: raise StorageError('Checkpoint decryption or integrity verification failed.') from None
    def _id(self,raw): return hmac.digest(self._idkey,raw,'sha256').hex()
    def _path(self,oid):
        if not isinstance(oid,str) or re.fullmatch(r'[0-9a-f]{64}',oid) is None: raise StorageError('Malformed checkpoint object ID.')
        return 'checkpoint/objects/'+oid[:2]+'/'+oid+'.enc'
    def _load_pointer(self):
        try: raw,sha=self.backend.get(POINTER)
        except Missing: self._sha=None; self._manifest=None; return None
        try: m=json.loads(self._open(POINTER,raw))
        except (ValueError,TypeError): raise StorageError('Malformed checkpoint manifest.') from None
        if m.get('format')!=1 or not re.fullmatch(r'[0-9a-f]{32}',m.get('run_id','')) or not isinstance(m.get('files'),dict) or not isinstance(m.get('generation'),int):
            raise StorageError('Unsupported checkpoint manifest.')
        self._sha,self._manifest=sha,m
        return m
    def current(self):
        m=self._manifest
        return None if m is None else {k:m[k] for k in ('run_id','generation','solves','gate','status','approval_id')}
    def inspect(self):
        self.backend.assert_private(); self._load_pointer()
        return self.current()
    def restore(self):
        self.backend.assert_private(); m=self._load_pointer()
        if m is None: raise Missing('No saved research checkpoint yet.')
        files=m['files']; total=0
        if len(files)>5000: raise StorageError('Too many files in checkpoint.')
        out=io.BytesIO()
        with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
            for name,ids in files.items():
                if not isinstance(name,str) or name.startswith('/') or '\\' in name or '..' in name.split('/') or not isinstance(ids,list): raise StorageError('Unsafe checkpoint manifest.')
                chunks=[]
                for oid in ids:
                    p=self._path(oid); raw=self._open(p,self.backend.get_blob(p))
                    if len(raw)>CHUNK or not hmac.compare_digest(self._id(raw),oid): raise StorageError('Checkpoint object mismatch.')
                    total+=len(raw)
                    if total>MAX_TOTAL: raise StorageError('Checkpoint exceeds recovery limit.')
                    chunks.append(raw)
                z.writestr(name,b''.join(chunks))
        return out.getvalue()
    def save(self,archive,*,initial=False):
        """Store only new encrypted chunks; atomically publish the new manifest last."""
        self.backend.assert_private()
        if initial:
            if self._load_pointer() is not None: raise Conflict('A checkpoint already exists; restore it instead of overwriting it.')
        elif self._manifest is None: raise StorageError('Restore or initialise the durable checkpoint first.')
        previous=self._manifest
        with zipfile.ZipFile(io.BytesIO(archive)) as z:
            infos=z.infolist()
            if len(infos)>5000 or len({i.filename for i in infos})!=len(infos) or sum(i.file_size for i in infos)>MAX_TOTAL: raise StorageError('Invalid checkpoint archive size or structure.')
            state=json.loads(z.read('run_state.json'))
            run_id=state.get('run_id','')
            if not re.fullmatch(r'[0-9a-f]{32}',run_id): raise StorageError('Invalid research run identifier.')
            pending=state.get('pending') or {}
            approval=pending.get('approval_id') or next((a['approval_id'] for a in reversed(state.get('approvals',[])) if a['gate']==3),None)
            n=sum(a['kind']=='ita_progress' and '_solve_' in a['path'] for a in state['artifacts'])
            if previous and (previous['run_id']!=run_id or previous['approval_id']!=approval or n<previous['solves']): raise Conflict('Run, approval or solver progress changed; refusing overwrite.')
            known={x for ids in previous['files'].values() for x in ids} if previous else set()
            files={}
            for i in infos:
                name=i.filename
                if name.startswith('/') or '..' in name.split('/') or '\\' in name: raise StorageError('Unsafe checkpoint archive.')
                ids=[]
                with z.open(i) as f:
                    while True:
                        buf=f.read(CHUNK)
                        if not buf: break
                        oid=self._id(buf); ids.append(oid)
                        if oid in known: continue
                        p=self._path(oid)
                        try: self.backend.put(p,self._seal(p,buf))
                        except Conflict:
                            # Recovery after an ambiguous response: existing object must decrypt to the exact chunk.
                            if not hmac.compare_digest(self._open(p,self.backend.get_blob(p)),buf): raise Conflict('Existing encrypted chunk differs.')
                        known.add(oid)
                files[name]=ids
        m={'format':1,'run_id':run_id,'generation':1 if previous is None else previous['generation']+1,'solves':n,'gate':state['next_gate'],'status':state['status'],'approval_id':approval,'files':files}
        raw=self._seal(POINTER,json.dumps(m,separators=(',',':'),sort_keys=True).encode())
        if len(raw)>900_000: raise StorageError('Encrypted manifest exceeds storage limit.')
        self._sha=self.backend.put(POINTER,raw,self._sha)
        self._manifest=m
        return {k:m[k] for k in ('run_id','generation','solves','gate','status','approval_id')}
