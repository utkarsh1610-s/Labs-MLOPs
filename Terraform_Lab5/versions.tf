terraform {
  required_version = ">= 1.9"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 8.0, < 9.0"
    }
    random = {
      source  = "hashicorp/random"
      version = ">= 3.6, < 4.0"
    }
  }

  # State lives in the GCS bucket created by ./bootstrap.
  # The bucket name is supplied at init time: terraform init -backend-config=backend.hcl
  # GCS backends lock the state automatically, so two applies can't run at once.
  backend "gcs" {
    prefix = "terraform-lab5/mlflow"
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
  zone    = var.zone

  default_labels = {
    lab        = "terraform-lab5"
    managed_by = "terraform"
  }
}
