"""Standard-library tests; fake Streamlit stops before any data access."""
import contextlib
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import private_access as access

# Synthetic fixture values only, never production credentials.
KEY = 'a' * 64
OTHER = 'b' * 64


class Stop(BaseException):
    pass


class FakeStreamlit:
    def __init__(self, key=None):
        self.secrets = {} if key is None else {'research_access': {'key': key}}
        self.session_state = {}
        self.sidebar = self
        self.callback = None
        self.logout = None
        self.errors = []
        self.warnings = []

    def title(self, *args): pass
    def caption(self, *args): pass
    def error(self, msg): self.errors.append(msg)
    def warning(self, msg): self.warnings.append(msg)
    def stop(self): raise Stop()
    def form(self, *args, **kwargs): return contextlib.nullcontext()
    def text_input(self, *args, **kwargs): return None
    def form_submit_button(self, *args, on_click, **kwargs): self.callback = on_click
    def button(self, *args, on_click, **kwargs): self.logout = on_click


class SecurityTests(unittest.TestCase):
    def blocked(self, app):
        with self.assertRaises(Stop):
            access.require_access(app)

    def unlock(self, app, supplied):
        self.blocked(app)
        app.session_state[access._KEY] = supplied
        app.callback()

    def test_missing_and_invalid_configuration_fail_closed(self):
        for key in (None, '', 'not-a-key', 'a'*63, 'A'*64):
            app = FakeStreamlit(key)
            self.blocked(app)
            self.assertTrue(app.warnings)
            self.assertIsNone(app.callback)

    def test_no_default_bypass(self):
        app = FakeStreamlit(KEY)
        self.blocked(app)
        self.assertNotIn(access._AUTH, app.session_state)

    def test_wrong_key_and_masked_error(self):
        app = FakeStreamlit(KEY)
        self.unlock(app, OTHER)
        self.assertNotIn(access._AUTH, app.session_state)
        self.assertNotIn(access._KEY, app.session_state)
        self.blocked(app)
        self.assertTrue(app.errors)
        self.assertNotIn(OTHER, repr(app.session_state))

    def test_correct_key_session_only(self):
        app = FakeStreamlit(KEY)
        self.unlock(app, KEY)
        access.require_access(app)
        self.assertNotIn(access._KEY, app.session_state)
        self.assertNotIn(KEY, repr(app.session_state))
        self.blocked(FakeStreamlit(KEY))

    def test_secret_rotation_revokes_session(self):
        app = FakeStreamlit(KEY)
        self.unlock(app, KEY)
        app.secrets['research_access']['key'] = OTHER
        self.blocked(app)
        self.assertNotIn(access._AUTH, app.session_state)

    def test_timeout_and_logout(self):
        app = FakeStreamlit(KEY)
        self.unlock(app, KEY)
        access.require_access(app)
        app.logout()
        self.blocked(app)
        self.unlock(app, KEY)
        with patch.object(access.time, 'time', return_value=time.time()+access._MAX_AGE_SECONDS+1):
            self.blocked(app)
        self.assertNotIn(access._AUTH, app.session_state)

    def test_gate_precedes_research_imports(self):
        source = (ROOT/'app.py').read_text()
        gate = source.index('require_access(st)')
        for token in ('import numpy', 'from analytics_core import', 'st.markdown(', 'st.file_uploader('):
            self.assertLess(gate, source.index(token))
        self.assertEqual(source.count('st.set_page_config('), 1)

if __name__ == '__main__':
    unittest.main(verbosity=2)
