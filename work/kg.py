# Wrapper: run Kaggle CLI with proxy-injected token (skip token introspection which needs the raw token).
import sys, os
os.environ.setdefault("KAGGLE_API_TOKEN", "proxy-injected")
from kaggle.api.kaggle_api_extended import KaggleApi
KaggleApi._introspect_token = lambda self, t: "yiting224"
from kaggle.cli import main
sys.argv[0] = "kaggle"
sys.exit(main())
