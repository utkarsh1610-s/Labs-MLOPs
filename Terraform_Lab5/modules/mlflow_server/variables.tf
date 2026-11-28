variable "project_id" {
  type = string
}

variable "name_prefix" {
  type = string
}

variable "name_suffix" {
  description = "Random suffix that makes the bucket name globally unique."
  type        = string
}

variable "region" {
  type = string
}

variable "zone" {
  type = string
}

variable "machine_type" {
  type = string
}

variable "subnetwork" {
  type = string
}

variable "network_tag" {
  type = string
}

variable "mlflow_version" {
  type = string

  validation {
    condition     = can(regex("^3\\.[0-9]+\\.[0-9]+$", var.mlflow_version))
    error_message = "mlflow_version must be an exact MLflow 3.x version, e.g. 3.18.0."
  }
}

variable "mlflow_port" {
  type = number
}

variable "noncurrent_artifact_days" {
  type = number
}

variable "force_destroy_bucket" {
  type = bool
}
