# Terraform Lab 5 – An MLflow Tracking Server on GCP, Built with Terraform

## Overview

This lab uses **Terraform 1.17** to build a small piece of real ML infrastructure on Google Cloud: a **self-hosted MLflow tracking server**. The models and plots it stores go in a private GCS bucket. It runs on the free-tier `e2-micro` VM by default. With one variable changed to a bigger VM, my [MLflow Lab 4](../MLflow_Lab4) pipeline can log to it instead of a local file (section 5.2).

One `terraform apply` creates 15 resources:

```
                       your laptop (only your IP is allowed in)
                                     │  http :5000
┌────────────────────────────────────┼──────────────────────────────────────────┐
│ GCP project                        ▼                                          │
│  ┌─ VPC mlflow-lab5-vpc ──────────────────────────────────┐                   │
│  │  firewall: tcp/5000 from allowed_cidrs only            │                   │
│  │  firewall: tcp/22 from Google IAP range only           │                   │
│  │  ┌─ subnet 10.10.0.0/24 ────────────────────────────┐  │                   │
│  │  │  VM mlflow-lab5-vm (e2-micro, Debian 12,         │  │   GCS bucket      │
│  │  │  Shielded VM, static IP)                         │──┼─► mlflow-lab5-    │
│  │  │   └ systemd: mlflow server                       │  │   artifacts-xxxx  │
│  │  │       runs + registry → SQLite on the VM disk    │  │   (private,       │
│  │  │       artifacts       → GCS bucket ──────────────┘  │    versioned)     │
│  │  └──────────────────────────────────────────────────┘  │                   │
│  └────────────────────────────────────────────────────────┘                   │
│  service account mlflow-lab5-sa: objectAdmin on that bucket + log/metric write │
│  APIs: compute, iam, storage (enabled by Terraform)                            │
└───────────────────────────────────────────────────────────────────────────────┘
   Terraform state → separate GCS bucket tf-state-lab5-xxxx (versioned, locked)
```

It is based on `Terraform_Labs/GCP/Lab1_Beginner` from the MLOps (IE-7374) course repo, which creates one VM and one bucket from a single `main.tf`. What I changed is listed in [Changes I made](#9-changes-i-made).

---

## 1. Prerequisites

| Tool | Version | Why it matters |
|---|---|---|
| **Terraform** | **1.9 or newer** (tested with 1.17.2) | the tests use `mock_provider` (1.7+) and the config uses `startswith` / `strcontains` (1.5+) |
| **Google Cloud CLI** (`gcloud`) | any recent version (tested with 593.0.0) | signs Terraform in to GCP and reads the VM's startup log |
| A **GCP project with billing enabled** | – | billing is required to create VMs, even free-tier ones |
| Permissions in that project | **Owner**, or: Service Usage Admin, Compute Admin, Storage Admin, Service Account Admin, Project IAM Admin | Terraform enables APIs, creates a service account and grants it roles |
| `curl` | any | `scripts/check_server.sh` |
| *(optional)* MLflow Lab 4 set up | – | only for section 5.2, logging a real pipeline to the server (needs `e2-small`) |

Providers, downloaded by `terraform init` and pinned in `.terraform.lock.hcl`:

| Provider | Tested version | Constraint |
|---|---|---|
| hashicorp/google | 8.12.0 | `>= 8.0, < 9.0` |
| hashicorp/random | 3.9.1 | `>= 3.6, < 4.0` |

**Installing Terraform**
- **macOS:** `brew tap hashicorp/tap && brew install hashicorp/tap/terraform`. Without Homebrew, download the zip from [releases.hashicorp.com/terraform](https://releases.hashicorp.com/terraform/), check it against the `SHA256SUMS` file, and put the `terraform` binary on your `PATH` (e.g. `~/.local/bin`).
- **Windows:** `winget install Hashicorp.Terraform`, or download the zip from the same page.
- **Linux:** follow [HashiCorp's apt/yum instructions](https://developer.hashicorp.com/terraform/install).

**Installing gcloud:** follow [cloud.google.com/sdk/docs/install](https://cloud.google.com/sdk/docs/install).

Check both:
```bash
terraform version
gcloud --version
```

### What it costs

| Resource | Cost |
|---|---|
| e2-micro VM, 20 GB standard disk | **free tier** in us-central1 / us-east1 / us-west1 (one e2-micro per billing account) |
| GCS buckets | free tier covers 5 GB in US regions; this lab stores a few MB |
| **Static external IP** | about **$0.005/hour** (~$3.60/month). External IPv4 addresses are not in the free tier. |
| Network egress | first 1 GB/month free |

**Run `terraform destroy` (section 8) when you are done.** A day of running costs a few cents.

---

## 2. Sign in to GCP

```bash
gcloud auth login                       # for gcloud commands
gcloud auth application-default login   # for Terraform (writes Application Default Credentials)
gcloud config set project YOUR_PROJECT_ID
```
Terraform's Google provider reads the **Application Default Credentials**. You don't need a downloaded service-account JSON key like the course lab uses: long-lived key files are easy to leak.

---

## 3. Step 0 – create the state bucket (once)

Terraform records everything it created in a **state file**. The main stack keeps that file in a GCS bucket, not on your laptop, so it's backed up, versioned and **locked** while an apply runs. That bucket has to exist first, so a small separate config in `bootstrap/` creates it:

```bash
git clone https://github.com/utkarsh1610-s/Labs-MLOPs.git
cd Labs-MLOPs/Terraform_Lab5/bootstrap

echo 'project_id = "YOUR_PROJECT_ID"' > terraform.tfvars
terraform init
terraform apply
```
Type `yes` when asked. **Success looks like** this:
```
Apply complete! Resources: 2 added, 0 changed, 0 destroyed.

Outputs:

state_bucket = "tf-state-lab5-53fee692"
```
`bootstrap/` keeps its own two-resource state locally. A bucket can't store the state of the config that creates it.

---

## 4. Deploy the MLflow server

### 4.1 Configure
```bash
cd ..                                      # back to Terraform_Lab5/
cp terraform.tfvars.example terraform.tfvars
cp backend.hcl.example backend.hcl
```
Edit **`terraform.tfvars`**:
```hcl
project_id    = "YOUR_PROJECT_ID"
allowed_cidrs = ["YOUR.PUBLIC.IP.ADDRESS/32"]   # find it with: curl -s https://ifconfig.me
```
Edit **`backend.hcl`**, using the bucket name from step 0:
```hcl
bucket = "tf-state-lab5-53fee692"
```
Or fill it in automatically:
```bash
echo "bucket = \"$(terraform -chdir=bootstrap output -raw state_bucket)\"" > backend.hcl
```
Both files are git-ignored, because they hold your project id and IP.

### 4.2 Init, plan, apply
```bash
terraform init -backend-config=backend.hcl
terraform plan -out=lab5.tfplan
terraform apply lab5.tfplan
```
`init` downloads the providers and connects to the GCS state bucket. `plan` should end with:
```
Plan: 15 to add, 0 to change, 0 to destroy.
```
`apply` takes about **2 minutes**. Enabling the Compute and IAM APIs takes about 1 minute of that the first time. **Success looks like** this:
```
Apply complete! Resources: 15 added, 0 changed, 0 destroyed.

Outputs:

artifact_bucket = "mlflow-lab5-artifacts-9d1b3e"
mlflow_url = "http://35.225.186.89:5000"
service_account = "mlflow-lab5-sa@YOUR_PROJECT_ID.iam.gserviceaccount.com"
ssh_command = "gcloud compute ssh mlflow-lab5-vm --zone us-central1-a --project YOUR_PROJECT_ID --tunnel-through-iap"
startup_log_command = "gcloud compute instances get-serial-port-output mlflow-lab5-vm ... | grep -i mlflow-setup"
vm_name = "mlflow-lab5-vm"
```

### 4.3 Wait for MLflow to start
Terraform is done, but the VM is still **installing MLflow from its startup script**. On an e2-micro this takes **about 10 minutes the first time**: about 7 minutes for `pip install`, then a few minutes for the first start. Later reboots skip the install and are ready in **about 3 minutes**.

Watch it:
```bash
$(terraform output -raw startup_log_command)
```
**Success looks like** this:
```
mlflow-setup: adding 2 GB swap
mlflow-setup: installing MLflow 3.18.0
mlflow-setup: started; waiting for health check
mlflow-setup: ready at http://35.225.186.89:5000
```

---

## 5. Use the server

### 5.1 Smoke test and UI
```bash
./scripts/check_server.sh
```
It waits for the server, then creates an experiment and a run, logs a metric and reads it back, all over MLflow's REST API with `curl`. **Success looks like** this (each dot is 10 seconds of waiting):
```
MLflow server: http://35.225.186.89:5000
waiting for /health ................. OK
created experiment smoke-test-20261128-014150 (id 2)
logged and read back smoke_metric on run a7fd847f6a0c4c598caa3cf30c62c063
PASS
```
Then open the `mlflow_url` output in your browser. You can only reach it **from the IP in `allowed_cidrs`**; from anywhere else the connection just times out. On an e2-micro the UI takes **about a minute** to load the first time; the `smoke-test-…` experiment then appears under **Experiments**.

MLflow's DNS-rebinding protection is on: a request with any Host header other than the static IP is refused.
```bash
curl -H "Host: evil.example.com" "$(terraform output -raw mlflow_url)/api/2.0/mlflow/experiments/search?max_results=1"
# Invalid Host header - possible DNS rebinding attack detected    (HTTP 403)
```

### 5.2 (Optional) Log MLflow Lab 4 to it – needs `e2-small`

**The free e2-micro is only good for light use**: the UI, the smoke test, and logging params and metrics. I tried running the full Lab 4 pipeline against it:
- It took **27 minutes**, and every candidate model and plot did reach the GCS bucket.
- When the register step **downloaded** a model back through the server, every request timed out after 120 seconds.
- The VM then stopped responding until it was reset, from memory swapping and no CPU credits left: 1 GB RAM and about a quarter of a CPU.

To use it with Lab 4, first switch to an `e2-small` (2 GB RAM, 2 shared vCPUs, about **$0.40/day** while running, not free). Add this line to `terraform.tfvars`:
```hcl
machine_type = "e2-small"
```
```bash
terraform apply   # stops the VM, changes the type, starts it again; the disk, IP and data stay
```
Then point Lab 4 at it. Lab 4 reads two environment variables, so no code changes are needed:
```bash
cd ../MLflow_Lab4
source .venv/bin/activate
export MLFLOW_TRACKING_URI=$(terraform -chdir=../Terraform_Lab5 output -raw mlflow_url)
export LAB4_ARTIFACT_ROOT=mlflow-artifacts:/lab4
python -m src.pipeline --max-evals 5
```
`LAB4_ARTIFACT_ROOT=mlflow-artifacts:/lab4` tells MLflow to upload artifacts **through the server** (`--serve-artifacts`). The server writes them to the GCS bucket with its own service account, so your laptop needs no GCS permissions. Check that the models are in GCS:
```bash
gcloud storage ls -r gs://$(terraform -chdir=../Terraform_Lab5 output -raw artifact_bucket)/mlartifacts/ | grep MLmodel
```
I only ran this end to end on the e2-micro, where it got as far as described above. I have not timed it on an `e2-small`.

---

## 6. Change the infrastructure

This is the course lab's "Part 3: Modifying Resources", using variables instead of editing resource blocks.

**Allow a second IP** (for example, a lab computer). Edit `terraform.tfvars`:
```hcl
allowed_cidrs = ["YOUR.IP/32", "OTHER.IP/32"]
```
```bash
terraform plan    # ~ module.network.google_compute_firewall.allow_mlflow will be updated in-place
terraform apply
```
Only the firewall rule changes. Nothing is recreated.

**Make the VM bigger:** set `machine_type = "e2-small"` and apply. Because of `allow_stopping_for_update = true`, Terraform stops the VM, changes the machine type and starts it again. The disk, IP, runs and models stay. (e2-small is not free: about $12/month.)

**Input checks:** bad values are rejected at `plan` time, before anything is created:
```bash
terraform plan -var 'allowed_cidrs=["0.0.0.0/0"]'
# Error: MLflow has no login; don't open it to the whole internet (0.0.0.0/0).
terraform plan -var 'machine_type=n2-standard-8'
# Error: machine_type must be one of e2-micro, e2-small, e2-medium (keeps the lab cheap).
```

---

## 7. Tests

```bash
terraform init -backend=false   # only needed if you never ran init with the backend
terraform fmt -check -recursive
terraform validate
terraform test
```
**Success looks like** `Success! 12 passed, 0 failed.`

The tests use **mock providers** (`mock_provider "google"`): Terraform fakes every GCP API call, so they need no credentials, create nothing and cost nothing.

| File | What it checks |
|---|---|
| `tests/mlflow_stack.tftest.hcl` | The whole stack: 3 APIs enabled and never disabled on destroy, resource names, the `mlflow_url` output, and that the firewall only opens port 5000 to `allowed_cidrs`. **Seven input checks:** rejects `0.0.0.0/0`, an invalid CIDR, an empty list, an expensive machine type, a zone outside the region, a bad name prefix, and a bad project id. |
| `tests/modules.tftest.hcl` | Each module on its own. **mlflow_server:** the bucket is private, IAM-only and versioned, with old versions expiring; the VM uses its own service account with only bucket + log/metric roles; Shielded VM is on; it uses the static IP and the firewall tag; the rendered startup script pins the MLflow version and contains the bucket and IP; MLflow's security middleware is never disabled; MLflow 2.x is rejected. **network:** custom-mode VPC, private Google access, port 5000 only from `allowed_cidrs`, SSH only from the IAP range. |

---

## 8. Destroy everything

```bash
terraform destroy                      # the 15 MLflow resources
terraform -chdir=bootstrap destroy     # then the state bucket
```
**Success looks like** `Destroy complete! Resources: 15 destroyed.` and then `Resources: 2 destroyed.`

The order matters: the main stack's state lives in the bootstrap bucket. The three APIs stay enabled (`disable_on_destroy = false`), so other things in your project keep working. Enabled APIs cost nothing.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Error: ... could not find default credentials` | Run `gcloud auth application-default login` |
| `Error 403: ... billing account ... disabled` | Link a billing account to the project in the console (**Billing → My projects**) |
| `Error 403: Permission ... iam.serviceAccounts.create` (or `setIamPolicy`) | Your account needs the roles listed in section 1 |
| `Error: Backend initialization required` | Run `terraform init -backend-config=backend.hcl` |
| `Error acquiring the state lock` | Another apply is running, or one crashed. Wait, or if you're sure nothing is running: `terraform force-unlock <LOCK_ID>` |
| `mlflow_url` times out in the browser | Your IP changed (home Wi-Fi, VPN, campus). Update `allowed_cidrs` and `terraform apply`. Or MLflow is still starting: run the `startup_log_command` output. |
| `Invalid Host header - possible DNS rebinding attack detected` (HTTP 403) | You're using a hostname that isn't the static IP. MLflow only accepts the hosts in `--allowed-hosts`. |
| The server stops responding (even `/health` times out) after heavy use | The e2-micro ran out of memory and CPU credits. Restart it: `gcloud compute instances reset $(terraform output -raw vm_name) --zone us-central1-a`, wait about 3 minutes, and use `e2-small` for heavy work (section 5.2). |
| Startup log says `did not become healthy within 10 minutes` | The script prints the last 40 lines of the MLflow service log under it. Most often the VM is out of CPU credits; it usually recovers within a few minutes (`check_server.sh` waits 10). |
| Debug on the VM | `$(terraform output -raw ssh_command)`, then `sudo journalctl -u mlflow -f`. SSH goes through Google's IAP tunnel; port 22 is not open to the internet. |
| `terraform test` says `Module not installed` | Run `terraform init -backend=false` again after adding modules or test files |

---

## 10. Changes I made

### 10.1 What gets built (core of this lab)

| Course GCP beginner lab | My lab | Why |
|---|---|---|
| An empty VM and an unrelated bucket | An **MLflow tracking server** whose artifact store is the bucket, used by MLflow Lab 4 | Infrastructure that does a real MLOps job |
| VM on the project's **default network** | Its own **custom-mode VPC + subnet** | The default network has broad pre-made firewall rules |
| No firewall rules of its own | **Port 5000 only from `allowed_cidrs`**, SSH only from Google's IAP range, and `0.0.0.0/0` rejected by a validation | MLflow has no login, so who can reach it is the only protection |
| VM runs as the **Compute Engine default service account** (project Editor) | **Its own service account** with `objectAdmin` on one bucket, plus log/metric writer | Least privilege: a compromised VM can't touch the rest of the project |
| Bucket with default settings and a hard-coded name (`terraform-lab-bucket-unique-12345`) that fails if anyone already took it | **Random suffix**, **public access prevention enforced**, **uniform bucket-level access**, **versioning**, and a **lifecycle rule** that deletes old versions after 30 days | Private by design, recoverable, and doesn't grow forever |
| Ephemeral IP | **Static IP**, passed into MLflow's `--allowed-hosts` | The URL survives reboots; MLflow 3 rejects unknown Host headers |
| No startup configuration | **`templatefile` startup script**: swap, a pinned MLflow install, a `systemd` service, a health check, and the service log printed on failure | The VM configures itself, and does it again on every boot |
| Plain VM | **Shielded VM** (secure boot, vTPM, integrity monitoring), **OS Login** | Hardened by default |
| APIs enabled by hand in the console | `google_project_service` for compute, iam and storage, with `disable_on_destroy = false` | Fully reproducible from an empty project |

### 10.2 How the Terraform is organized

| Course lab | Mine |
|---|---|
| One `main.tf` with hard-coded values | `versions.tf`, `variables.tf`, `main.tf`, `outputs.tf`, and **two reusable modules** (`modules/network`, `modules/mlflow_server`) |
| Project id typed into the provider block | **Variables** with types, defaults and **validation** (CIDRs, machine type, zone in region, name format, project id format, MLflow 3.x) |
| No outputs | Outputs for the URL, bucket, service account, a ready-made SSH command, and the startup-log command |
| **Local state** (`terraform.tfstate` on your laptop) | **Remote state in GCS**: versioned, **locked** during applies, created by a separate `bootstrap/` config |
| No provider version pins | `required_version`, provider constraints, and a committed `.terraform.lock.hcl` |
| `default_labels` missing | Every resource is labelled `lab=terraform-lab5`, `managed_by=terraform` |
| Service-account **JSON key file** in `GOOGLE_APPLICATION_CREDENTIALS` | `gcloud auth application-default login`, so no long-lived key file to leak |

### 10.3 Outdated parts of the course lab

| Course lab | Problem | Mine |
|---|---|---|
| `machine_type = "f1-micro"` | retired machine type; **e2-micro** is the free-tier VM now | `e2-micro` |
| `image = "debian-cloud/debian-11"` | Debian 11 is end-of-life | `debian-cloud/debian-12` |

### 10.4 Testing

| Course lab | Mine |
|---|---|
| No tests | **12 `terraform test` runs with mocked providers**, plus `fmt` and `validate` |
| Check by looking at the console | `scripts/check_server.sh`: health check, then create an experiment and a run, log a metric and read it back over the REST API |

### 10.5 Things I found while deploying

| Finding | What I did |
|---|---|
| `pip install mlflow` runs out of memory on a 1 GB e2-micro | The startup script adds 2 GB of swap first |
| With `--workers 2`, the first start took **more than 5 minutes** on an e2-micro (shared vCPU, burst credits used up by the install) | `--workers 1`: a reboot now reaches healthy in **under 3 minutes**. The script waits up to 10 minutes and prints the service log if it doesn't come up. |
| MLflow 3 rejects requests whose Host header isn't allow-listed (DNS-rebinding protection) | Pass the static IP to `--allowed-hosts` and `--cors-allowed-origins`, instead of turning the protection off (a test checks it stays on) |
| The full MLflow Lab 4 pipeline is too heavy for an e2-micro: uploads to GCS worked, but model downloads timed out and the VM froze | Kept `e2-micro` as the free default for this lab. Documented `machine_type = "e2-small"` for real use (section 5.2). The `machine_type` validation allows it. |

---

## 11. Project structure

```
Terraform_Lab5/
├── bootstrap/
│   └── main.tf                     # step 0: versioned GCS bucket for remote state
├── modules/
│   ├── network/                    # VPC, subnet, 2 firewall rules
│   │   ├── main.tf  variables.tf  outputs.tf
│   └── mlflow_server/              # bucket, service account + IAM, static IP, VM
│       ├── main.tf  variables.tf  outputs.tf
│       └── templates/startup.sh.tftpl   # rendered with templatefile(), runs on every boot
├── tests/
│   ├── mlflow_stack.tftest.hcl     # whole stack + input checks (mocked)
│   └── modules.tftest.hcl          # each module on its own (mocked)
├── scripts/
│   └── check_server.sh             # curl-only smoke test of the deployed server
├── versions.tf                     # Terraform/provider versions, GCS backend, provider
├── variables.tf                    # inputs with validation
├── main.tf                         # APIs + the two modules
├── outputs.tf                      # URL, bucket, SSH and log commands
├── terraform.tfvars.example        # copy to terraform.tfvars (git-ignored)
├── backend.hcl.example             # copy to backend.hcl (git-ignored)
├── .terraform.lock.hcl             # exact provider versions
└── .gitignore                      # state, plans, .terraform/, tfvars, backend.hcl
```
