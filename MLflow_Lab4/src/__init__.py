import os
import warnings

# MLflow 3.18 prints a hint about an AI-agent "skill" every time it is imported.
# It has nothing to do with this lab, so turn it off (must run before `import mlflow`).
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# Our only integer column is the 0/1 label, which is never missing, so MLflow's
# "integer columns can't represent missing values" hint does not apply here.
warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer", category=UserWarning)
