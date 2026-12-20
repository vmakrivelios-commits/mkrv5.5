"""One background runner per dedicated private repository, independent of browser sessions.
Scientific execution uses the unchanged native engine. Save and acknowledge exactly one
native solve before starting the next. Never execute another research gate automatically.
"""
from __future__ import annotations
import threading, tempfile
from pathlib import Path
from private_store import StorageError

EXPECTED_CODE='936d8776f56be56fcf51f584be1f9b355323df14ed4ccb86fd9cf4a97384c20c'

def count_solves(state):
    return sum(a['kind']=='ita_progress' and '_solve_' in a['path'] for a in state['artifacts'])

def approved_gate(engine,s):
    p=s.get('pending')
    if s.get('next_gate')!=3 or s.get('profile')!='ita_scoped' or not p or p.get('gate')!=3 or not engine.supported_plan(p['config']):
        raise ValueError('Only an explicitly approved, scoped native Gate 3 run can be automated.')
    if s.get('code_sha256')!=EXPECTED_CODE: raise ValueError('Pinned scientific build mismatch.')
    return p['approval_id']

class Job:
    def __init__(self,engine,store,archive=None,*,allow_blocked_retry=False,expected_code=EXPECTED_CODE):
        self.engine,self.store,self.archive=engine,store,archive
        self.expected_code=expected_code
        self.allow_blocked_retry=allow_blocked_retry
        self._stop=threading.Event(); self._lock=threading.Lock()
        self._info={'phase':'starting','durable_solves':0,'local_solves':0,'generation':0,'gate':3,'message':'Preparing and validating checkpoint.'}
        self._tmp=tempfile.TemporaryDirectory(prefix='mkrv_durable_')
        self.root=Path(self._tmp.name)/'run'; self._thread=threading.Thread(target=self._run,name='mkrv-native-runner',daemon=True)
    def start(self): self._thread.start()
    def stop(self): self._stop.set()
    def alive(self): return self._thread.is_alive()
    def view(self):
        with self._lock: return dict(self._info)
    def _set(self,**kwargs):
        with self._lock: self._info.update(kwargs)
    def _persist(self):
        z=self.engine.checkpoint(self.root); n=count_solves(self.engine.status(self.root))
        self._set(local_solves=n,message='Saving encrypted checkpoint; next solve waits for acknowledgement.')
        m=self.store.save(z)
        self._set(durable_solves=m['solves'],generation=m['generation'],gate=m['gate'])
        return m
    def _run(self):
        try:
            if self.engine.code_fingerprint()!=self.expected_code:
                raise ValueError('Pinned scientific build differs; nothing has been run.')
            init=self.archive is not None
            archive=self.archive if init else self.store.restore()
            self.archive=None
            self.engine.restore(self.root,archive)
            s=self.engine.status(self.root)
            if s.get('next_gate')==4 and not init:
                self._set(phase='complete',gate=4,local_solves=count_solves(s),durable_solves=count_solves(s),message='Gate 3 already completed. Gate 4 awaits human approval.'); return
            approval=approved_gate(self.engine,s)
            if s.get('status')=='blocked' and not self.allow_blocked_retry:
                raise ValueError('Native run is blocked. Review the recovery checkpoint before explicitly retrying.')
            n=count_solves(s)
            self._set(local_solves=n,approval=approval,run_id=s['run_id'])
            if init:
                self._set(message='Saving initial encrypted checkpoint before any new calculation.')
                m=self.store.save(self.engine.checkpoint(self.root),initial=True)
            else: m=self.store.current()
            if not m or m['run_id']!=s['run_id'] or m['approval_id']!=approval or m['solves']!=n:
                raise StorageError('Durable pointer does not match the restored native run.')
            self._set(durable_solves=n,generation=m['generation'],phase='running',message='Approved native calculation running.')
            # At most the approved absolute ceiling + a final replay to reconcile tables.
            params=s['pending']['config']['analyses'][0]['params']['common']
            ceiling=params.get('max_solves')
            if not isinstance(ceiling,int) or not 1<=ceiling<=10000: raise ValueError('Unsupported native solver ceiling.')
            for _ in range(ceiling+1):
                if self._stop.is_set(): self._set(phase='paused',message='Paused after the last durable checkpoint.'); return
                s=self.engine.status(self.root)
                if approved_gate(self.engine,s)!=approval: raise ValueError('Gate approval changed. Stopped.')
                before=count_solves(s)
                self._set(phase='running',message='Executing one verified native solve.')
                try: result=self.engine.advance(self.root,slice_size=1)
                except Exception:
                    # Even if the native method fails, preserve any already committed verified result.
                    self._persist()
                    self._set(phase='blocked',message='Native analysis blocked. Verified state was saved; review the checkpoint before retrying.'); return
                after=count_solves(result)
                if after<before or after-before>1: raise ValueError('Unexpected solver accounting. Stopped.')
                m=self._persist()
                if result['next_gate']==4:
                    self._set(phase='complete',message='Gate 3 completed and saved. Gate 4 awaits human approval.'); return
                if result['next_gate']!=3 or result['status']!='paused' or after!=before+1:
                    raise ValueError('Unexpected native gate state. Stopped.')
            self._set(phase='blocked',message='Execution safety ceiling reached. Review the saved checkpoint.')
        except StorageError as e:
            self._set(phase='blocked',message=str(e)+' The runner will not start the next solve.')
        except Exception as e:
            # Never include arbitrary solver/source text or secret-bearing exception arguments.
            self._set(phase='blocked',message='Native validation or execution stopped ('+type(e).__name__+'). Check the recovery checkpoint and pinned environment.')
    def recovery_archive(self):
        if self.alive(): raise RuntimeError('Wait until the runner is stopped.')
        return self.engine.checkpoint(self.root)

class Registry:
    def __init__(self): self._lock=threading.Lock(); self._jobs={}
    def get(self,name):
        with self._lock: return self._jobs.get(name)
    def start(self,name,engine,store,archive=None,*,allow_blocked_retry=False):
        with self._lock:
            prior=self._jobs.get(name)
            if prior and prior.alive(): raise RuntimeError('A native calculation is already running.')
            if prior and prior.view()['local_solves']>prior.view()['durable_solves']:
                raise RuntimeError('Download and reconcile the unsynced local checkpoint before replacing this job.')
            job=Job(engine,store,archive,allow_blocked_retry=allow_blocked_retry); self._jobs[name]=job; job.start(); return job

registry=Registry()
