# A dedicated VPC instead of the project's "default" network, which has broad
# pre-made firewall rules (e.g. SSH and RDP open to 0.0.0.0/0).

resource "google_compute_network" "vpc" {
  name                    = "${var.name_prefix}-vpc"
  auto_create_subnetworks = false
}

resource "google_compute_subnetwork" "subnet" {
  name                     = "${var.name_prefix}-subnet"
  region                   = var.region
  network                  = google_compute_network.vpc.id
  ip_cidr_range            = var.subnet_cidr
  private_ip_google_access = true # reach GCS over Google's network
}

# MLflow UI / REST API: only from the CIDRs you list (your own IP).
resource "google_compute_firewall" "allow_mlflow" {
  name          = "${var.name_prefix}-allow-mlflow"
  network       = google_compute_network.vpc.name
  direction     = "INGRESS"
  source_ranges = var.allowed_cidrs
  target_tags   = [var.server_tag]

  allow {
    protocol = "tcp"
    ports    = [tostring(var.mlflow_port)]
  }
}

# SSH only through Identity-Aware Proxy. 35.235.240.0/20 is the range Google's
# IAP tunnel connects from; port 22 is never open to the internet.
resource "google_compute_firewall" "allow_iap_ssh" {
  name          = "${var.name_prefix}-allow-iap-ssh"
  network       = google_compute_network.vpc.name
  direction     = "INGRESS"
  source_ranges = ["35.235.240.0/20"]
  target_tags   = [var.server_tag]

  allow {
    protocol = "tcp"
    ports    = ["22"]
  }
}
