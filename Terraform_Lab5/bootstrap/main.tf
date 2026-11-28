# Step 0 — run once. Creates the GCS bucket that stores the main stack's state.
#
# This config keeps its own (tiny) state on your laptop, because the remote
# bucket it creates can't hold the state of the thing that creates it.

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
}

provider "google" {
  project = var.project_id
  region  = var.region
}

variable "project_id" {
  description = "GCP project id."
  type        = string
}

variable "region" {
  description = "Region for the state bucket."
  type        = string
  default     = "us-central1"
}

resource "random_id" "suffix" {
  byte_length = 4
}

resource "google_storage_bucket" "tf_state" {
  name     = "tf-state-lab5-${random_id.suffix.hex}"
  location = var.region

  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = true # lab only: lets `terraform destroy` remove old state versions

  # Every write of the state file keeps the previous version, so a bad apply can be rolled back.
  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      num_newer_versions = 10
      with_state         = "ARCHIVED"
    }
    action {
      type = "Delete"
    }
  }

  labels = {
    lab     = "terraform-lab5"
    purpose = "terraform-state"
  }
}

output "state_bucket" {
  description = "Put this in ../backend.hcl as `bucket`."
  value       = google_storage_bucket.tf_state.name
}
