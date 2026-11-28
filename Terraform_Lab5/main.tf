# MLflow tracking server on GCP:
#   APIs  ->  network (VPC, subnet, firewall)  ->  mlflow_server (bucket, service account, IP, VM)

locals {
  required_apis = [
    "compute.googleapis.com", # VMs, networks, firewall, IP addresses
    "iam.googleapis.com",     # service accounts
    "storage.googleapis.com", # artifact bucket
  ]
}

# Turn the APIs on from Terraform instead of clicking in the console.
# disable_on_destroy = false: destroying the lab must not switch APIs off for
# anything else in the project.
resource "google_project_service" "apis" {
  for_each           = toset(local.required_apis)
  service            = each.value
  disable_on_destroy = false
}

resource "random_id" "suffix" {
  byte_length = 3
}

module "network" {
  source = "./modules/network"

  name_prefix   = var.name_prefix
  region        = var.region
  subnet_cidr   = var.subnet_cidr
  allowed_cidrs = var.allowed_cidrs
  mlflow_port   = 5000
  server_tag    = "${var.name_prefix}-server"

  depends_on = [google_project_service.apis]
}

module "mlflow_server" {
  source = "./modules/mlflow_server"

  project_id               = var.project_id
  name_prefix              = var.name_prefix
  name_suffix              = random_id.suffix.hex
  region                   = var.region
  zone                     = var.zone
  machine_type             = var.machine_type
  subnetwork               = module.network.subnet_self_link
  network_tag              = "${var.name_prefix}-server"
  mlflow_version           = var.mlflow_version
  mlflow_port              = 5000
  noncurrent_artifact_days = var.noncurrent_artifact_days
  force_destroy_bucket     = var.force_destroy_bucket

  depends_on = [google_project_service.apis]
}
