output "mlflow_url" {
  description = "Open in a browser, or use as MLFLOW_TRACKING_URI. Takes ~5 minutes after apply to come up."
  value       = "http://${module.mlflow_server.external_ip}:5000"
}

output "artifact_bucket" {
  description = "GCS bucket where MLflow stores models, plots and other artifacts."
  value       = module.mlflow_server.bucket_name
}

output "vm_name" {
  value = module.mlflow_server.vm_name
}

output "service_account" {
  description = "Identity the VM runs as. It can only use the artifact bucket and write logs/metrics."
  value       = module.mlflow_server.service_account_email
}

output "ssh_command" {
  description = "SSH through Google's IAP tunnel (port 22 is not open to the internet)."
  value       = "gcloud compute ssh ${module.mlflow_server.vm_name} --zone ${var.zone} --project ${var.project_id} --tunnel-through-iap"
}

output "startup_log_command" {
  description = "Follow the server's install / startup log."
  value       = "gcloud compute instances get-serial-port-output ${module.mlflow_server.vm_name} --zone ${var.zone} --project ${var.project_id} | grep -i mlflow-setup"
}
