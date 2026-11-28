# Artifact bucket + least-privilege service account + static IP + VM running MLflow.

locals {
  bucket_name = "${var.name_prefix}-artifacts-${var.name_suffix}"
}

# ---------- artifact storage ----------
resource "google_storage_bucket" "artifacts" {
  name     = local.bucket_name
  location = var.region

  uniform_bucket_level_access = true       # IAM only, no per-object ACLs
  public_access_prevention    = "enforced" # can never be made public
  force_destroy               = var.force_destroy_bucket

  versioning {
    enabled = true # an overwritten or deleted model can be recovered...
  }

  lifecycle_rule {
    condition {
      days_since_noncurrent_time = var.noncurrent_artifact_days # ...for this many days
    }
    action {
      type = "Delete"
    }
  }
}

# ---------- identity ----------
# The VM gets its own service account instead of the Compute Engine default
# account (which has the project-wide Editor role).
resource "google_service_account" "mlflow" {
  account_id   = "${var.name_prefix}-sa"
  display_name = "MLflow tracking server (Terraform Lab 5)"
}

# Read/write objects in this one bucket only.
resource "google_storage_bucket_iam_member" "artifacts_rw" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.mlflow.email}"
}

# Send VM logs and metrics to Cloud Logging / Monitoring.
resource "google_project_iam_member" "logging" {
  for_each = toset(["roles/logging.logWriter", "roles/monitoring.metricWriter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.mlflow.email}"
}

# ---------- network address ----------
# Static, so the URL (and MLflow's allowed-hosts list) survives VM restarts.
resource "google_compute_address" "mlflow" {
  name   = "${var.name_prefix}-ip"
  region = var.region
}

# ---------- VM ----------
resource "google_compute_instance" "mlflow" {
  name         = "${var.name_prefix}-vm"
  machine_type = var.machine_type
  zone         = var.zone
  tags         = [var.network_tag]

  # Lets Terraform change machine_type etc. by stopping the VM first.
  allow_stopping_for_update = true

  boot_disk {
    initialize_params {
      image = "debian-cloud/debian-12"
      size  = 20
      type  = "pd-standard" # 30 GB of standard PD is in the free tier
    }
  }

  network_interface {
    subnetwork = var.subnetwork
    access_config {
      nat_ip = google_compute_address.mlflow.address
    }
  }

  service_account {
    email  = google_service_account.mlflow.email
    scopes = ["cloud-platform"] # access is limited by the IAM roles above, not by scopes
  }

  shielded_instance_config {
    enable_secure_boot          = true
    enable_vtpm                 = true
    enable_integrity_monitoring = true
  }

  metadata = {
    enable-oslogin = "TRUE"
    startup-script = templatefile("${path.module}/templates/startup.sh.tftpl", {
      mlflow_version = var.mlflow_version
      bucket         = google_storage_bucket.artifacts.name
      port           = var.mlflow_port
      external_ip    = google_compute_address.mlflow.address
    })
  }

  # The VM must not start before it is allowed to write to the bucket.
  depends_on = [google_storage_bucket_iam_member.artifacts_rw]
}
