output "network_name" {
  value = google_compute_network.vpc.name
}

output "subnet_self_link" {
  value = google_compute_subnetwork.subnet.self_link
}

output "mlflow_firewall_source_ranges" {
  value = google_compute_firewall.allow_mlflow.source_ranges
}
