"""Isolated native Workbench entry point. The original top-level files remain byte-for-byte pinned."""
from pathlib import Path
import sys
import streamlit as st
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.append(str(Path(__file__).resolve().parent))
from private_access import require_access
st.set_page_config(page_title='Makryvelios Research Workbench · Durable ITA',page_icon='🔒',layout='wide')
require_access(st)
import research_pipeline as rp
from research_pipeline_ui import pipeline_ui
from private_store import GitHubPrivateRepo, EncryptedCheckpointStore, StorageError
from durable_worker import registry,EXPECTED_CODE

st.title('Makryvelios Research Workbench')
st.caption('Native research pipeline · durable Gate 3 candidate')
if rp.code_fingerprint()!=EXPECTED_CODE:
    st.error('Pinned native scientific build mismatch. Execution disabled.')
    st.stop()

def credentials():
    try:
        c=st.secrets['research_checkpoint']; r=str(c['repository']); t=str(c['token']); k=str(c['encryption_key'])
        if k==st.secrets['research_access']['key']: raise ValueError('Use separate keys')
        return r,t,k
    except Exception:
        return None

def make_store(c):
    return EncryptedCheckpointStore(GitHubPrivateRepo(c[0],c[1]),c[2])

mode=st.radio('Research pipeline',['Durable Gate 3','Classic Gates 0–6'],horizontal=True)
if mode=='Classic Gates 0–6':
    st.info('The original pipeline is unchanged. For Gate 3, use the durable execution mode. Import the verified private checkpoint at Gate 4 to continue writing and review.')
    pipeline_ui(); st.stop()

c=credentials()
if c is None:
    st.warning('Durable storage is not configured. No research data will be uploaded. The owner must configure the private repository and distinct secrets.')
    st.stop()
name=c[0]
st.info('This runner uses the original numerical engine and exact approved plan. Each new solver result is saved as an encrypted incremental checkpoint before the next solve. The host can still restart; reconnect and resume the last saved state. Do not start another deployment against the same checkpoint repository.')
job=registry.get(name)
if job:
    @st.fragment(run_every=5)
    def monitor():
        info=job.view(); cols=st.columns(3)
        cols[0].metric('Durably saved verified solves',info['durable_solves'])
        cols[1].metric('Verified locally',info['local_solves'])
        cols[2].metric('Checkpoint generation',info['generation'])
        st.write('State: **'+info['phase']+'**'); st.caption(info['message'])
        if info['local_solves']>info['durable_solves']:
            st.warning('Some verified local results are not yet confirmed in durable storage. Do not replace this session.')
        if job.alive():
            if st.button('Pause after current solve and save',key='durable_pause'): job.stop(); st.info('Pause requested; the current native solver may take up to its approved limit.')
        else:
            if st.button('Prepare local private recovery archive',key='prepare_durable_local'):
                try: st.session_state['_durable_recovery_archive']=job.recovery_archive()
                except Exception: st.error('Recovery archive not available. The previously saved remote checkpoint is unchanged.')
            if st.session_state.get('_durable_recovery_archive'):
                st.download_button('Download PRIVATE recovery checkpoint',st.session_state['_durable_recovery_archive'],'private_research_checkpoint.zip','application/zip')
            if st.button('Refresh execution controls',key='durable_refresh'): st.rerun()
    monitor()
    if job.alive(): st.stop()

if st.button('Check private storage / saved progress'):
    try:
        m=make_store(c).inspect()
        st.session_state['_durable_remote_info']=m
        if m is None: st.success('Dedicated private storage verified; no initial checkpoint yet.')
    except StorageError as e: st.error(str(e)); st.session_state.pop('_durable_remote_info',None)
info=st.session_state.get('_durable_remote_info')
if info:
    st.write('Last saved run:',info['run_id'][:12]); st.metric('Saved verified solves',info['solves']); st.caption('Checkpoint generation '+str(info['generation'])+' · Gate '+str(info['gate'])+' · '+info['status'])
if st.button('Prepare saved private checkpoint for download'):
    try:
        store=make_store(c); data=store.restore()
        # Validate before making the archive downloadable; no solver runs.
        import tempfile
        with tempfile.TemporaryDirectory() as d: rp.restore(Path(d)/'run',data)
        st.session_state['_durable_remote_archive']=data
    except StorageError as e: st.error(str(e))
    except Exception: st.error('Saved checkpoint did not pass the pinned native restore validation.')
if st.session_state.get('_durable_remote_archive'):
    st.download_button('Download verified PRIVATE checkpoint',st.session_state['_durable_remote_archive'],'private_research_checkpoint.zip','application/zip')

st.subheader('Start or resume approved Gate 3')
archive=st.file_uploader('Initial trusted private checkpoint (only when storage is empty)',type=['zip'])
confirm=st.checkbox('I approve unattended consecutive execution of the already recorded exact Gate 3 configuration, with encrypted private checkpoints. Stop at Gate 4 or on error.')
retry=st.checkbox('I reviewed the previous error and explicitly authorise retry of the unchanged blocked configuration',value=False)
if st.button('Start / resume approved calculation',type='primary',disabled=not confirm):
    try:
        store=make_store(c)
        # Do not replace a saved remote run or change scientific configuration.
        existing=store.inspect()
        if existing and archive: st.error('A saved checkpoint exists. Remove the upload and resume it instead.'); st.stop()
        if not existing and not archive: st.error('Upload the initial trusted checkpoint first.'); st.stop()
        prior=registry.get(name)
        if prior and prior.view()['local_solves']>prior.view()['durable_solves']:
            st.error('Unsynced verified results exist in this worker. Download and reconcile its private checkpoint before replacing it.'); st.stop()
        st.session_state.pop('_durable_recovery_archive',None)
        registry.start(name,rp,store,archive.getvalue() if archive else None,allow_blocked_retry=retry)
        st.rerun()
    except StorageError as e: st.error(str(e))
    except RuntimeError as e: st.error(str(e))

st.caption('No automatic approval or execution of manuscript, editorial, or release stages. The original ITA-PB deployment is not modified.')
