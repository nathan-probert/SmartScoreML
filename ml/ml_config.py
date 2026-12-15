"""Supabase client and environment for the ML pipeline.

The ML code's own copy of the two settings it used to import from
smartscore/config.py, so ml/ imports nothing from the Lambda app.
"""

import os

from dotenv import load_dotenv
from supabase import Client, create_client

load_dotenv()

ENV = os.environ.get("ENV", "dev")

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")

# Service role client: the ML tables (Player-Snapshots, ML-Daily-Features,
# Storage) have no public RLS policies.
SUPABASE_ADMIN_CLIENT: Client = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
