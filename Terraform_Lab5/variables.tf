variable "project_id" {
  description = "GCP project id to deploy into."
  type        = string

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{4,28}[a-z0-9]$", var.project_id))
    error_message = "project_id must be a valid GCP project id (6-30 chars, lowercase letters, digits, hyphens)."
  }
}

variable "region" {
  description = "Region. us-central1, us-east1 and us-west1 are the regions where an e2-micro is in the free tier."
  type        = string
  default     = "us-central1"
}

variable "zone" {
  description = "Zone for the VM; must be inside var.region."
  type        = string
  default     = "us-central1-a"

  validation {
    condition     = startswith(var.zone, var.region)
    error_message = "zone must be in the chosen region (e.g. us-central1-a for us-central1)."
  }
}

variable "name_prefix" {
  description = "Prefix for every resource name."
  type        = string
  default     = "mlflow-lab5"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,18}[a-z0-9]$", var.name_prefix))
    error_message = "name_prefix must be 4-20 chars: lowercase letters, digits and hyphens, starting with a letter."
  }
}

variable "allowed_cidrs" {
  description = "CIDR ranges allowed to reach the MLflow UI/API (port 5000). Use your own IP as x.x.x.x/32."
  type        = list(string)

  validation {
    condition     = length(var.allowed_cidrs) > 0 && alltrue([for c in var.allowed_cidrs : can(cidrhost(c, 0))])
    error_message = "allowed_cidrs must be a non-empty list of valid CIDR ranges, e.g. [\"203.0.113.7/32\"]."
  }

  validation {
    condition     = !contains(var.allowed_cidrs, "0.0.0.0/0")
    error_message = "MLflow has no login; don't open it to the whole internet (0.0.0.0/0)."
  }
}

variable "machine_type" {
  description = "VM machine type. e2-micro is free-tier eligible."
  type        = string
  default     = "e2-micro"

  validation {
    condition     = contains(["e2-micro", "e2-small", "e2-medium"], var.machine_type)
    error_message = "machine_type must be one of e2-micro, e2-small, e2-medium (keeps the lab cheap)."
  }
}

variable "mlflow_version" {
  description = "MLflow version installed on the server. Matches MLflow_Lab4."
  type        = string
  default     = "3.18.0"
}

variable "subnet_cidr" {
  description = "IP range of the lab subnet."
  type        = string
  default     = "10.10.0.0/24"
}

variable "noncurrent_artifact_days" {
  description = "Days to keep overwritten/deleted artifact versions before they are removed."
  type        = number
  default     = 30

  validation {
    condition     = var.noncurrent_artifact_days >= 1 && var.noncurrent_artifact_days <= 365
    error_message = "noncurrent_artifact_days must be between 1 and 365."
  }
}

variable "force_destroy_bucket" {
  description = "Allow `terraform destroy` to delete the artifact bucket even if it has objects. True for a lab; false for anything real."
  type        = bool
  default     = true
}
