"""Single-owner access boundary for the isolated RW deployment.

The 256-bit bearer key exists only in Streamlit secrets and in the owner's
password manager, not in this repository. No public/demo bypass is supported.
"""
from __future__ import annotations

import hashlib
import hmac
import re
import time

_AUTH = '_rw_access_grant'
_ISSUED = '_rw_access_issued'
_KEY = '_rw_access_entry'
_ERROR = '_rw_access_error'
_MAX_AGE_SECONDS = 24 * 60 * 60


def _digest(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        return None
    return hashlib.sha256(value.encode('ascii')).hexdigest()


def _forget(st):
    # The pipeline run is temporary. Its owner must export a checkpoint first.
    holder = st.session_state.get('_v6_pipeline_temp')
    if holder is not None:
        try:
            holder.cleanup()
        except Exception:
            pass
    st.session_state.clear()


def require_access(st):
    """Stop before importing/rendering any research functions unless authorised."""
    try:
        expected = _digest(st.secrets['research_access']['key'])
    except Exception:
        expected = None
    session = st.session_state
    if expected is None:
        _forget(st)
        st.title('Makryvelios Research Workbench')
        st.warning('Private workspace locked. The owner must configure access in Streamlit Secrets.')
        st.stop()
        return

    grant = session.get(_AUTH)
    issued = session.get(_ISSUED)
    if (isinstance(grant, str) and hmac.compare_digest(grant, expected)
            and type(issued) in (float, int)
            and 0 <= time.time() - issued < _MAX_AGE_SECONDS):
        st.sidebar.button('Lock workspace (save checkpoint first)', key='_rw_access_logout',
                          on_click=lambda: _forget(st))
        return
    if grant is not None:
        _forget(st)

    st.title('Makryvelios Research Workbench')
    st.caption('Restricted research workspace · enter your private access key.')
    if session.pop(_ERROR, False):
        st.error('Access denied. Check your private key.')

    def unlock():
        supplied = _digest(session.pop(_KEY, None))
        if supplied is not None and hmac.compare_digest(supplied, expected):
            session[_AUTH] = expected
            session[_ISSUED] = time.time()
            session.pop(_ERROR, None)
        else:
            session.pop(_AUTH, None)
            session.pop(_ISSUED, None)
            session[_ERROR] = True

    with st.form('_rw_access_form', clear_on_submit=True):
        st.text_input('Private access key', type='password', key=_KEY)
        st.form_submit_button('Unlock workspace', on_click=unlock)
    st.stop()
