"""Integration suite for the isolated candidate with the full workbench runtime.
Run separately on the test deployment before migrating any real checkpoint.
"""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from test_rw_resume_unit import fixture
import ita_advanced as ia
import research_pipeline as rp

OLD_CODE='a0c4d15b23e70dc2276ffd1a13ec6a1a0074fc3247e4211c8bee983b4490d02c'


def init(root):
    f,p=fixture()
    rp.new_run(root,[('projects.csv',f.to_csv(index=False).encode())],
               'Synthetic optimisation QA',profile='ita_scoped')
    rp.approve(root,1,{'cleaning':{'projects.csv':{'trim':False,'normalise_headers':False}},
        'integration':{'mode':'separate','sources':['projects.csv'],'reason':'Synthetic test'},
        'missingness_policy':'No missing model inputs','review_note':'QA'},'Synthetic test')
    rp.advance(root)
    rp.approve(root,2,{'research_questions':[{'id':'RQ1','group':'QA','question':'Optimisation test?','type':'scenario'}],
        'hypotheses':[],'source_notes':[],'gap':'Fixture','literature_limitations':'Not research'},'Synthetic test')
    rp.advance(root)
    cfg={'analyses':[{'id':'ITA','method':'ita_advanced','params':p,'rq_ids':['RQ1'],
                     'reason':'QA','assumptions':'Fixture','figures':False}],
         'multiplicity':'not_applicable','scope_note':'Fixture'}
    rp.approve(root,3,cfg,'Synthetic test')
    return cfg


class PipelineResumeTests(unittest.TestCase):
    def test_batch_restore_and_gate_approval(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run'
            init(root)
            a=rp.status(root)['pending']
            real=ia.milp
            with patch.object(ia,'milp',wraps=real) as mock:
                s=rp.advance(root,slice_size=1)
                self.assertEqual(s['next_gate'],3)
                self.assertEqual(s['status'],'paused')
                self.assertEqual(s['pending'],a)
                self.assertFalse(s['tables'])
                self.assertEqual(mock.call_count,1)
                # Round-trip private archive in a fresh workspace.
                z=rp.checkpoint(root)
                restored=Path(d)/'restored'
                rp.restore(restored,z)
                for _ in range(20):
                    s=rp.advance(restored,slice_size=5)
                    if s['next_gate']==4: break
                self.assertEqual(s['next_gate'],4)
                self.assertIsNone(s['pending'])
                self.assertEqual(s['approvals'][-1]['approval_id'],a['approval_id'])
                self.assertEqual(mock.call_count,14)
                self.assertEqual(sum(x['kind']=='ita_progress' and '_solve_' in x['path'] for x in s['artifacts']),14)
                rp.status(restored)

    def test_explicit_migration_and_reapproval(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run'
            cfg=init(root)
            # Synthetic stand-in for the old state layout only. Never edit real
            # checkpoint state. Keep the current synthetic test environment.
            state=rp.status(root)
            old_config=state['pending']
            state['application_version']='6.4.0-rc4'
            state['code_sha256']=OLD_CODE
            rp.state_write(root,state)
            with patch.object(rp,'code_fingerprint',return_value=OLD_CODE):
                raw=rp.checkpoint(root)
            with self.assertRaisesRegex(ValueError,'Application code changed'):
                rp.restore(Path(d)/'strict',raw)
            migrated=Path(d)/'migration'
            s=rp.restore(migrated,raw,migrate_rc4=True)
            self.assertEqual(s['next_gate'],3)
            self.assertEqual(s['status'],'awaiting_approval')
            self.assertIsNone(s['pending'])
            self.assertEqual(len(s['approvals']),2)
            self.assertEqual(rp.load(migrated/'migration/rc4_original_state.json')['pending'],old_config)
            with self.assertRaisesRegex(ValueError,'Explicit approval'):
                rp.advance(migrated)
            altered=json.loads(json.dumps(cfg)); altered['scope_note']='changed'
            with self.assertRaisesRegex(ValueError,'exact original'):
                rp.approve(migrated,3,altered,'Synthetic test')
            rp.approve(migrated,3,cfg,'Synthetic test')
            self.assertEqual(rp.status(migrated)['pending']['config_sha256'],old_config['config_sha256'])
            self.assertNotEqual(rp.status(migrated)['pending']['approval_id'],old_config['approval_id'])


if __name__=='__main__': unittest.main(verbosity=2)
