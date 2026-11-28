variable "name_prefix" {
  type = string
}

variable "region" {
  type = string
}

variable "subnet_cidr" {
  type = string

  validation {
    condition     = can(cidrhost(var.subnet_cidr, 0))
    error_message = "subnet_cidr must be a valid CIDR range."
  }
}

variable "allowed_cidrs" {
  type = list(string)
}

variable "mlflow_port" {
  type = number
}

variable "server_tag" {
  description = "Network tag the firewall rules apply to."
  type        = string
}
