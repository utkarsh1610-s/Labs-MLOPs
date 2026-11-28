# Tests each module on its own, so assertions can see the module's resources
# directly. Mocked providers: no GCP calls, no cost.

mock_provider "google" {
  mock_resource "google_compute_address" {
    defaults = {
      address = "203.0.113.10"
    }
  }
  mock_resource "google_service_account" {
    defaults = {
      email = "mlflow-lab5-sa@test-project-123.iam.gserviceaccount.com"
    }
  }
}

# ---------- modules/mlflow_server ----------
run "server_bucket_vm_and_iam" {
  command = apply

  module {
    source = "./modules/mlflow_server"
  }

  variables {
    project_id               = "test-project-123"
    name_prefix              = "mlflow-lab5"
    name_suffix              = "abc123"
    region                   = "us-central1"
    zone                     = "us-central1-a"
    machine_type             = "e2-micro"
    subnetwork               = "projects/test-project-123/regions/us-central1/subnetworks/mlflow-lab5-subnet"
    network_tag              = "mlflow-lab5-server"
    mlflow_version           = "3.18.0"
    mlflow_port              = 5000
    noncurrent_artifact_days = 30
    force_destroy_bucket     = true
  }

  # bucket
  assert {
    condition     = google_storage_bucket.artifacts.name == "mlflow-lab5-artifacts-abc123"
    error_message = "bucket name should be prefix-artifacts-suffix"
  }
  assert {
    condition     = google_storage_bucket.artifacts.public_access_prevention == "enforced"
    error_message = "artifact bucket must never be public"
  }
  assert {
    condition     = google_storage_bucket.artifacts.uniform_bucket_level_access
    error_message = "bucket should use IAM only (uniform bucket-level access)"
  }
  assert {
    condition     = google_storage_bucket.artifacts.versioning[0].enabled
    error_message = "versioning should be on so overwritten models can be recovered"
  }
  assert {
    condition     = one(google_storage_bucket.artifacts.lifecycle_rule[0].condition).days_since_noncurrent_time == 30
    error_message = "old artifact versions should expire after noncurrent_artifact_days"
  }

  # identity
  assert {
    condition     = google_compute_instance.mlflow.service_account[0].email == google_service_account.mlflow.email
    error_message = "VM must run as its own service account, not the Compute Engine default"
  }
  assert {
    condition     = google_storage_bucket_iam_member.artifacts_rw.role == "roles/storage.objectAdmin"
    error_message = "service account gets object access on the bucket only"
  }
  assert {
    condition     = toset(keys(google_project_iam_member.logging)) == toset(["roles/logging.logWriter", "roles/monitoring.metricWriter"])
    error_message = "the only project-level roles should be log and metric writing"
  }

  # VM
  assert {
    condition     = google_compute_instance.mlflow.machine_type == "e2-micro"
    error_message = "machine type should come from the variable"
  }
  assert {
    condition     = google_compute_instance.mlflow.shielded_instance_config[0].enable_secure_boot
    error_message = "Shielded VM secure boot should be on"
  }
  assert {
    condition     = google_compute_instance.mlflow.network_interface[0].access_config[0].nat_ip == "203.0.113.10"
    error_message = "VM should use the reserved static IP"
  }
  assert {
    condition     = contains(google_compute_instance.mlflow.tags, "mlflow-lab5-server")
    error_message = "VM needs the network tag the firewall rules target"
  }

  # rendered startup script
  assert {
    condition     = strcontains(google_compute_instance.mlflow.metadata["startup-script"], "MLFLOW_VERSION=\"3.18.0\"")
    error_message = "startup script should pin the MLflow version"
  }
  assert {
    condition     = strcontains(google_compute_instance.mlflow.metadata["startup-script"], "BUCKET=\"mlflow-lab5-artifacts-abc123\"")
    error_message = "startup script should point MLflow at the artifact bucket"
  }
  assert {
    condition     = strcontains(google_compute_instance.mlflow.metadata["startup-script"], "EXTERNAL_IP=\"203.0.113.10\"")
    error_message = "startup script should allow the static IP as a Host header"
  }
  assert {
    condition     = !strcontains(google_compute_instance.mlflow.metadata["startup-script"], "disable-security-middleware")
    error_message = "MLflow's security middleware must stay on"
  }
}

run "server_rejects_mlflow_2" {
  command = plan

  module {
    source = "./modules/mlflow_server"
  }

  variables {
    project_id               = "test-project-123"
    name_prefix              = "mlflow-lab5"
    name_suffix              = "abc123"
    region                   = "us-central1"
    zone                     = "us-central1-a"
    machine_type             = "e2-micro"
    subnetwork               = "x"
    network_tag              = "t"
    mlflow_version           = "2.9.2"
    mlflow_port              = 5000
    noncurrent_artifact_days = 30
    force_destroy_bucket     = true
  }

  expect_failures = [var.mlflow_version]
}

# ---------- modules/network ----------
run "network_firewall_rules" {
  command = apply

  module {
    source = "./modules/network"
  }

  variables {
    name_prefix   = "mlflow-lab5"
    region        = "us-central1"
    subnet_cidr   = "10.10.0.0/24"
    allowed_cidrs = ["198.51.100.7/32"]
    mlflow_port   = 5000
    server_tag    = "mlflow-lab5-server"
  }

  assert {
    condition     = google_compute_network.vpc.auto_create_subnetworks == false
    error_message = "use a custom-mode VPC, not auto subnets"
  }
  assert {
    condition     = google_compute_subnetwork.subnet.private_ip_google_access
    error_message = "subnet should reach Google APIs privately"
  }
  assert {
    condition     = google_compute_firewall.allow_mlflow.source_ranges == toset(["198.51.100.7/32"])
    error_message = "MLflow port must only be open to allowed_cidrs"
  }
  assert {
    condition     = one(one(google_compute_firewall.allow_mlflow.allow).ports) == "5000"
    error_message = "only the MLflow port should be opened"
  }
  assert {
    condition     = google_compute_firewall.allow_iap_ssh.source_ranges == toset(["35.235.240.0/20"])
    error_message = "SSH must only be reachable through IAP"
  }
}
