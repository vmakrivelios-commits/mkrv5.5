"""Synthetic transport/worker tests; no research data, no network or private key required."""
import io,json,time,unittest,zipfile, threading
from pathlib import Path
from private_store import EncryptedCheckpointStore, StorageError, Missing, Conflict, POINTER
from durable_worker import Job, EXPECTED_CODE, count_solves

class Backend:
    def __init__(self): self.data={};self.counter=0;self.private=True;self.fail=False;self.guard=threading.Lock()
    def assert_private(self):
        if not self.private: raise StorageError('Not private')
    def get(self,p):
        if p not in self.data: raise Missing('not found')
        return self.data[p]
    def get_blob(self,p):return self.get(p)[0]
    def put(self,p,b,sha=None):
        with self.guard:
            if self.fail: raise StorageError('Storage unavailable')
            if p in self.data and self.data[p][1]!=sha: raise Conflict('CAS')
            if p not in self.data and sha is not None: raise Conflict('CAS')
            self.counter+=1; tag=str(self.counter); self.data[p]=(b,tag);return tag

KEY='1a'*32
RUN='bc'*16
APPROVAL='exact-approved-config'
def state(n=0,gate=3,status='paused'):
    p={'gate':3,'approval_id':APPROVAL,'config':{'analyses':[{'params':{'common':{'max_solves':10}}}]}}
    return {'run_id':RUN,'next_gate':gate,'status':status,'profile':'ita_scoped','code_sha256':EXPECTED_CODE,'pending':p if gate==3 else None,'approvals':[] if gate==3 else [p],'artifacts':[{'kind':'ita_progress','path':f'S1_solve_{i:06d}.json'} for i in range(n)]}
def archive(s):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('run_state.json',json.dumps(s)); z.writestr('inputs/private.csv','PRIVATE synthetic dataset\n'+('a'*600000))
        for a in s['artifacts']: z.writestr(a['path'],'synthetic optimum '+a['path'])
    return b.getvalue()

def zipmap(raw):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:return {x:z.read(x) for x in z.namelist()}

class FakeEngine:
    def __init__(self,target=4,backend=None,fail_at=None): self.target=target;self.calls=0;self.backend=backend;self.fail_at=fail_at
    def code_fingerprint(self):return EXPECTED_CODE
    def supported_plan(self,p):return True
    def restore(self,root,data):
        root.mkdir(parents=True,exist_ok=True); (root/'state.json').write_bytes(zipmap(data)['run_state.json'])
    def status(self,root):return json.loads((root/'state.json').read_text())
    def checkpoint(self,root):return archive(self.status(root))
    def advance(self,root,slice_size=None):
        assert slice_size==1;self.calls+=1
        n=count_solves(self.status(root))+1
        s=state(n,4 if n==self.target else 3,'awaiting_approval' if n==self.target else 'paused')
        (root/'state.json').write_text(json.dumps(s))
        if self.backend and self.calls==self.fail_at:self.backend.fail=True
        return s

class TransportTests(unittest.TestCase):
    def test_roundtrip_incremental_ciphertext_and_restore(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY); a=archive(state(1));s.save(a,initial=True); before=set(b.data)
        for payload,_ in b.data.values(): self.assertNotIn(b'PRIVATE synthetic dataset',payload);self.assertNotIn(b'run_state.json',payload)
        t=EncryptedCheckpointStore(b,KEY);self.assertEqual(zipmap(t.restore()),zipmap(a));self.assertEqual(t.current()['solves'],1)
        a2=archive(state(2));t.save(a2); self.assertLessEqual(len(set(b.data)-before),3); self.assertEqual(zipmap(EncryptedCheckpointStore(b,KEY).restore()),zipmap(a2))
    def test_wrong_key_tamper_and_public_fail_closed(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY);s.save(archive(state(1)),initial=True)
        with self.assertRaises(StorageError):EncryptedCheckpointStore(b,'ca'*32).restore()
        p=next(x for x in b.data if x!=POINTER); raw,sha=b.data[p];b.data[p]=(raw[:-1]+bytes([raw[-1]^1]),sha)
        with self.assertRaises(StorageError):EncryptedCheckpointStore(b,KEY).restore()
        b.private=False
        with self.assertRaises(StorageError):s.inspect()
    def test_concurrent_writer_cannot_replace_pointer(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY);s.save(archive(state(1)),initial=True)
        t=EncryptedCheckpointStore(b,KEY);t.restore();s.save(archive(state(2)))
        with self.assertRaises(Conflict):t.save(archive(state(3)))
        self.assertEqual(EncryptedCheckpointStore(b,KEY).inspect()['solves'],2)
        with self.assertRaises(Conflict):EncryptedCheckpointStore(b,KEY).save(archive(state(0)),initial=True)
    def test_rollback_on_storage_failure(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY);s.save(archive(state(1)),initial=True);b.fail=True
        with self.assertRaises(StorageError):s.save(archive(state(2)))
        b.fail=False;self.assertEqual(EncryptedCheckpointStore(b,KEY).inspect()['solves'],1)
    def test_run_change_rejected(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY);s.save(archive(state(1)),initial=True);x=state(2);x['run_id']='ad'*16
        with self.assertRaises(Conflict):s.save(archive(x))
    def test_approval_change_rejected(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY);s.save(archive(state(1)),initial=True);x=state(2);x['pending']['approval_id']='other'
        with self.assertRaises(Conflict):s.save(archive(x))

class WorkerTests(unittest.TestCase):
    def join(self,j):
        j.start();j._thread.join(10);self.assertFalse(j.alive())
    def test_single_solve_commit_and_gate4_stop(self):
        b=Backend();e=FakeEngine();j=Job(e,EncryptedCheckpointStore(b,KEY),archive(state(1)));self.join(j)
        self.assertEqual(e.calls,3);self.assertEqual(j.view()['phase'],'complete');self.assertEqual(j.view()['durable_solves'],4);self.assertEqual(EncryptedCheckpointStore(b,KEY).inspect()['gate'],4)
    def test_disconnect_resume_preserves_completed_solves(self):
        b=Backend();s=EncryptedCheckpointStore(b,KEY);s.save(archive(state(2)),initial=True)
        e=FakeEngine();j=Job(e,EncryptedCheckpointStore(b,KEY));self.join(j);self.assertEqual(e.calls,2);self.assertEqual(j.view()['durable_solves'],4)
    def test_storage_failure_stops_next_solve(self):
        b=Backend();e=FakeEngine(backend=b,fail_at=2);j=Job(e,EncryptedCheckpointStore(b,KEY),archive(state(0)));self.join(j)
        self.assertEqual(e.calls,2);self.assertEqual(j.view()['phase'],'blocked');self.assertEqual(j.view()['local_solves'],2);self.assertEqual(j.view()['durable_solves'],1)
        b.fail=False; self.assertEqual(EncryptedCheckpointStore(b,KEY).inspect()['solves'],1)
    def test_no_pending_approval_no_calculation(self):
        b=Backend();e=FakeEngine();s=state(0);s['pending']=None;j=Job(e,EncryptedCheckpointStore(b,KEY),archive(s));self.join(j);self.assertEqual(e.calls,0);self.assertEqual(j.view()['phase'],'blocked');self.assertFalse(b.data)
    def test_pause_no_new_solve(self):
        b=Backend();e=FakeEngine();j=Job(e,EncryptedCheckpointStore(b,KEY),archive(state(0)));j.stop();self.join(j);self.assertEqual(e.calls,0);self.assertEqual(j.view()['phase'],'paused')

if __name__=='__main__': unittest.main()
