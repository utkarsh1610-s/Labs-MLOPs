output "external_ip" {
  value = google_compute_address.mlflow.address
}

output "bucket_name" {
  value = google_storage_bucket.artifacts.name
}

output "vm_name" {
  value = google_compute_instance.mlflow.name
}

output "service_account_email" {
  value = google_service_account.mlflow.email
}
