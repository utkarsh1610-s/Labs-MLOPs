# terraform test — runs with mocked providers: no GCP credentials, no resources, no cost.
#   terraform init -backend=false && terraform test

mock_provider "google" {
  # Mocks make up random strings by default; give the IP a realistic value so
  # the startup-script assertions below can check it.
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

mock_provider "random" {}

variables {
  project_id    = "test-project-123"
  allowed_cidrs = ["198.51.100.7/32"]
}

# ---------- the happy path ----------
run "creates_the_expected_stack" {
  command = apply

  assert {
    condition     = length(google_project_service.apis) == 3
    error_message = "compute, iam and storage APIs should be enabled"
  }

  assert {
    condition     = alltrue([for s in google_project_service.apis : s.disable_on_destroy == false])
    error_message = "destroying the lab must not disable APIs for the rest of the project"
  }

  assert {
    condition     = module.mlflow_server.vm_name == "mlflow-lab5-vm"
    error_message = "VM name should come from name_prefix"
  }

  assert {
    condition     = output.mlflow_url == "http://203.0.113.10:5000"
    error_message = "mlflow_url should point at the static IP on port 5000"
  }

  assert {
    condition     = startswith(output.artifact_bucket, "mlflow-lab5-artifacts-")
    error_message = "bucket name should be prefix + random suffix"
  }
}

run "network_rules_are_narrow" {
  command = apply

  assert {
    condition     = module.network.mlflow_firewall_source_ranges == toset(["198.51.100.7/32"])
    error_message = "MLflow port must only be open to allowed_cidrs"
  }
}

# ---------- input validation ----------
run "rejects_open_internet" {
  command = plan
  variables {
    allowed_cidrs = ["0.0.0.0/0"]
  }
  expect_failures = [var.allowed_cidrs]
}

run "rejects_invalid_cidr" {
  command = plan
  variables {
    allowed_cidrs = ["300.1.2.3/32"]
  }
  expect_failures = [var.allowed_cidrs]
}

run "rejects_empty_cidr_list" {
  command = plan
  variables {
    allowed_cidrs = []
  }
  expect_failures = [var.allowed_cidrs]
}

run "rejects_expensive_machine" {
  command = plan
  variables {
    machine_type = "n2-standard-8"
  }
  expect_failures = [var.machine_type]
}

run "rejects_zone_outside_region" {
  command = plan
  variables {
    zone = "europe-west1-b"
  }
  expect_failures = [var.zone]
}

run "rejects_bad_name_prefix" {
  command = plan
  variables {
    name_prefix = "MLflow_Lab5"
  }
  expect_failures = [var.name_prefix]
}

run "rejects_bad_project_id" {
  command = plan
  variables {
    project_id = "x"
  }
  expect_failures = [var.project_id]
}
