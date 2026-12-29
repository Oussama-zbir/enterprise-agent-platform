# AWS deployment (Terraform)

The production shape of the platform: the same image as `docker compose`, run
on ECS Fargate behind an HTTPS load balancer, with PostgreSQL on RDS, the model
on Amazon Bedrock under the task's own IAM role, and every credential in Secrets
Manager.

> **Status: this configuration has never been applied to an AWS account.** It is
> validated by `terraform validate` and by a `terraform test` suite that applies it
> against mocked providers (see [Testing](#testing)), and the container settings
> it produces have been checked against the application's own production
> validators. Mocks prove the configuration's logic, not AWS's behaviour: a real
> apply can still find quota, permission or service-availability problems.

```mermaid
flowchart LR
    client(["clients<br/>allowed CIDRs"])

    subgraph vpc["VPC, two zones"]
        subgraph public["public subnets"]
            alb["ALB<br/>HTTPS only, TLS 1.3 policy"]
            nat["NAT gateway"]
        end
        subgraph private["private subnets"]
            api["ECS Fargate service<br/>API tasks x2<br/>read-only, non-root"]
            schema["schema task<br/>one-off DDL"]
            rds[("RDS PostgreSQL 17<br/>Multi-AZ, encrypted,<br/>TLS enforced")]
        end
    end

    sm["Secrets Manager<br/>database URL<br/>API clients"]
    bedrock["Amazon Bedrock<br/>bedrock-mantle"]
    ecr["ECR<br/>immutable tags"]

    client -->|443| alb -->|8000| api -->|5432| rds
    schema --> rds
    api -->|via NAT| bedrock
    sm -. injected at start .-> api
    ecr -. image .-> api
```

## What gets created

| File | Resources |
| --- | --- |
| `network.tf` | VPC with a public and a private `/20` in each of two zones, NAT (one shared, or one per zone), and three security groups that each admit only the tier in front of them. |
| `alb.tf` | Application load balancer with a single HTTPS listener and a target group health-checked on `/health`. |
| `ecs.tf` | ECR repository, log group, cluster, the API service, and the one-off schema task definition. |
| `database.tf` | RDS PostgreSQL 17, its parameter group, and two secrets: the connection string and the API credentials. |
| `iam.tf` | The execution role (used by ECS to start tasks) and the task role (used by the application). |

## Design decisions

**The password never enters Terraform state.** It comes from an *ephemeral*
`random_password` and reaches RDS (`password_wo`) and the connection-string
secret (`secret_string_wo`) as write-only attributes, so neither the state file
nor a saved plan contains it. Because Terraform cannot read the value back, it
cannot detect drift, so rotation is explicit: bump `db_password_version` and
both resources get the new password in the same apply. The tests assert that
the stored `password` and `secret_string` are null.

**API tokens are not Terraform's to issue.** The `api-clients` secret is created
without a value. Tokens are put there by whoever issues them, so they appear in
neither this repository nor its state. The application refuses to start in
production without them, so a forgotten step fails at boot, not at a
customer's first request.

**The task role can call one model and nothing else.** The Anthropic SDK's
Bedrock client signs requests as the `bedrock-mantle` service. The task role
allows `bedrock-mantle:CreateInference` with a `bedrock-mantle:Model` condition
equal to `llm_model`. If a prompt-injected agent somehow got hold of the
credentials, it could spend tokens on the configured model and do nothing else
in the account. Pulling images, writing logs and reading secrets belong to the
*execution* role, which ECS uses and the application never holds. Both trust
policies pin `aws:SourceAccount`.

**No plaintext port at all.** The load balancer listens only on 443. An
HTTP-to-HTTPS redirect would be the friendlier default, but it would answer a
request whose bearer token had already crossed the network in the clear.

**The connection budget is checked at plan time.** A rolling deployment runs old
and new tasks side by side (`maximum_percent = 200`), each with its own pool. A
precondition on the service refuses any plan where `2 × desired_count ×
db_pool_max_size + 10` exceeds `db_max_connections`. Without it, the overflow
would show up as connection errors halfway through the first deployment after a
scale-up.

**Releases roll themselves back.** Image tags are immutable, so a task
definition names exactly one build. The deployment circuit breaker returns the
service to the last task definition that passed its health checks.

**Long runs survive the load balancer.** `POST /tasks/{id}/run` holds the
request open for the whole agent run. The ALB idle timeout is 300 s, not the
default 60 s, and target deregistration waits as long as the container's
`stopTimeout` (120 s, the Fargate maximum) so a draining task can finish its
in-flight runs. Background execution is the real fix; see Limitations.

**The schema is a job, not a startup step.** This keeps the compose design: a
one-off task definition runs `python -m enterprise_agent_platform.tasks.postgres`
and exits. It has no task role, because it needs no AWS permissions.

## Deploying

State is not configured in `versions.tf`, because where it lives belongs to the
account, not the repository. An S3 backend with native locking (Terraform 1.10+)
is enough:

```hcl
terraform {
  backend "s3" {
    bucket       = "my-terraform-state"
    key          = "enterprise-agent-platform/terraform.tfstate"
    region       = "us-east-1"
    encrypt      = true
    use_lockfile = true
  }
}
```

Before the first apply you need an ACM certificate for the domain the service
will answer on, and Bedrock model access for `llm_model` in the region.

```bash
cd deploy/aws
cp terraform.tfvars.example terraform.tfvars   # certificate, CIDRs, model, desired_count = 0
terraform init && terraform apply

# 1. Push the image. Fargate defaults to ARM64 here; build for the same arch.
REPO=$(terraform output -raw ecr_repository_url)
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
docker buildx build --platform linux/arm64 -t "$REPO:0.1.0" --push ../..

# 2. Issue the API credentials (tokens of at least 32 characters).
aws secretsmanager put-secret-value \
  --secret-id "$(terraform output -raw api_clients_secret_arn)" \
  --secret-string file://api-clients.json

# 3. Create the schema.
eval "$(terraform output -raw schema_task_command)"

# 4. Start the service: set desired_count = 2 in terraform.tfvars, then
terraform apply
```

Later releases push a new tag, set `image_tag`, and `terraform apply`. Run the
schema task first if the release changes the schema.

## Testing

```bash
terraform fmt -check -recursive
terraform init -backend=false
terraform validate
terraform test          # 18 runs against mocked providers, no credentials
```

No local install is needed: prefix each command with
`docker run --rm -v "$PWD":/w -w /w hashicorp/terraform:1.17` in place of
`terraform`. CI runs all four on every push.

The suite checks the configuration's security and wiring properties: the task
role's single permission and its model condition; the execution role's exact
secret ARNs; that no credential or demo switch is a plain environment variable;
read-only, non-root, capability-free containers; write-only password handling;
private, encrypted, TLS-only storage; security-group chaining; the HTTPS-only
listener; the rollback circuit breaker; NAT layout in both modes; tracing
wiring; and that the connection-budget precondition and the variable validations
reject what they should. Mutating the configuration (for example, making the
database public or adding a second Bedrock action) fails the suite.

## Limitations

- **Never applied** (see the top of this file).
- **`sslmode=require` encrypts but does not verify.** Verifying the server needs
  the RDS CA bundle in the image and `sslmode=verify-full`. Inside a private VPC
  the risk is limited, but it is not zero.
- **One database role.** The API and the schema task share one user, so the
  API can run DDL. Separate roles (an owner for migrations and a DML-only role
  for the service) belong with a real migration tool.
- **Egress is "443 anywhere" through NAT.** Narrowing it to Bedrock, ECR,
  Secrets Manager and CloudWatch Logs requires VPC interface endpoints, which
  cost more per hour than the NAT gateway at this scale.
- **No autoscaling, WAF or DNS record.** Desired count is fixed; the ALB has no
  web ACL; the Route 53 record for the certificate's name is left to the
  account's DNS setup.
- **No OTel collector.** Tracing is switched on by pointing `otlp_endpoint` at an
  existing HTTPS collector; an ADOT sidecar would be the self-contained
  alternative.
