import mlflow
from mlflow.tracking import MlflowClient


# Connect to the running MLflow server
mlflow.set_tracking_uri("http://127.0.0.1:5000")

client = MlflowClient()


# Retrieve the existing experiment
experiment = client.get_experiment_by_name(
    "house-price-prediction"
)

print("\nEXPERIMENT")
print("Name:", experiment.name)
print("ID:", experiment.experiment_id)


# Retrieve the specific run
run_id = "eb169291b37a4490adbb9854f55dce85"

run = client.get_run(run_id)


print("\nRUN INFORMATION")
print("Run ID:", run.info.run_id)
print("Status:", run.info.status)


# Display hyperparameters
print("\nHYPERPARAMETERS")

for name, value in run.data.params.items():
    print(f"{name}: {value}")


# Display evaluation metrics
print("\nEVALUATION METRICS")

for name, value in run.data.metrics.items():
    print(f"{name}: {value}")


# Retrieve artifact information
print("\nMODEL ARTIFACTS")

artifacts = client.list_artifacts(run_id)

for artifact in artifacts:
    print(artifact.path, artifact.is_dir)


print("\nMLFLOW VERIFICATION COMPLETED")
