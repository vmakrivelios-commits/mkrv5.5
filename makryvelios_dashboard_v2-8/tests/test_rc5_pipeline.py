"""Integration test for the fully installed staging environment — synthetic only."""
import io,zipfile
import pandas as pd
import research_pipeline as rp
import ita_advanced as ia
from test_rc5_native import fixture

def test_rc5_full_pipeline_private_checkpoint(tmp_path):
    f,c,p=fixture();root=tmp_path/'run'
    s=rp.new_run(root,[('projects.csv',f.to_csv(index=False).encode())],'Synthetic RC5 integration QA',profile='ita_scoped')
    def step(g,cfg):rp.approve(root,g,cfg,'Synthetic QA only');return rp.advance(root)
    step(1,{'cleaning':{'projects.csv':{'trim':False,'normalise_headers':False}},'integration':{'mode':'separate','sources':['projects.csv'],'reason':'Synthetic test'},'missingness_policy':'No missing model inputs','review_note':'Synthetic QA'})
    step(2,{'research_questions':[{'id':'RQ1','group':'QA','question':'Synthetic optimisation test?','type':'scenario'}],'hypotheses':[],'source_notes':[],'gap':'Fixture','literature_limitations':'Not research'})
    methods={'S1':{},'S2':{},'S4':{},'PB':p}
    params={'common':c,'methods':methods,'scope':'scoped_components','excluded':{k:'Outside synthetic scope' for k in ia.REGISTRY if k not in methods},'scope_note':'Synthetic only'}
    s=step(3,{'analyses':[{'id':'ITA_PB','method':'ita_advanced','params':params,'rq_ids':['RQ1'],'reason':'Synthetic QA','assumptions':'Fixture','figures':True}],'multiplicity':'not_applicable','scope_note':'Synthetic only'})
    assert s['next_gate']==4
    key=next(k for k,v in s['tables'].items() if v['name']=='ITA PB round summary')
    art='03_execution/ITA_PB_pb_rounds.png';assert art in {v['path'] for v in s['artifacts']}
    t=rp.evidence(root,key);i=t['columns'].index('green');n=t['rows'][0][i]
    cfg={'markdown':f'# Synthetic QA only\n## Methodology\nFixture.\n## Results\n|Measure|Count|\n|---|---|\n|Green round 1|{n}|\n![Synthetic round classification](native:ITA_PB_pb_rounds.png)\n## Discussion\nSynthetic only.\n## Limitations\nNo actual data.\n## References\nNo external literature.','rq_answers':[{'id':'RQ1','status':'answered','answer':'Synthetic output exists.','evidence_ids':[key]}],'hypothesis_assessments':[],'numeric_claims':[{'table_id':key,'row':0,'column':'green','value':n,'decimals':0,'text':'Synthetic count'}],'bibliography':[],'originality_note':'No scientific novelty claim.'}
    s=step(4,cfg);doc=next(a['path'] for a in s['artifacts'] if a['path'].endswith('/manuscript.docx'))
    with zipfile.ZipFile(root/doc) as z:
        assert b'<w:tbl>' in z.read('word/document.xml')
        assert any(k.startswith('word/media/') for k in z.namelist())
    s=step(5,{'review_scope':'Synthetic structural QA'})
    s=step(6,{'issues':[{'row':i,'status':'accepted_limitation','resolution':'Synthetic QA only'} for i in range(s['review_count'])],'human_review_note':'No empirical claim','reference_review':'Not applicable to synthetic fixture','data_sharing_note':'Private checkpoint only','shareable_paths':[]})
    assert s['status']=='candidate_complete'
    restored=rp.restore(tmp_path/'restored',rp.checkpoint(root));assert restored['execution_sha256']==s['execution_sha256']
    assert not any(a['path'].endswith('SELECTED_FOR_PUBLISHER.zip') for a in restored['artifacts'])
