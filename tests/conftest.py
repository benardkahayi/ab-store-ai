"""Test-wide settings, applied before any app module loads .env.

python-dotenv never overrides variables that are already set, so values set
here win over the developer's .env. Tests that need the key set their own
(see tests/test_website_key.py).
"""

import os

# The website key protects the real API; API tests call endpoints directly.
os.environ["WEBSITE_API_KEY"] = ""
