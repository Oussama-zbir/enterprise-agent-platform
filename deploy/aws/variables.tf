variable "name" {
  description = "Prefix for every resource name."
  type        = string
  default     = "eap"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{1,20}$", var.name))
    error_message = "name must be 2-21 lowercase letters, digits or hyphens, starting with a letter."
  }
}

variable "environment" {
  description = "Deployment environment, passed to the application as EAP_ENVIRONMENT."
  type        = string
  default     = "production"

  validation {
    # The application refuses the demo provider, the demo tools and the
    # in-memory store in production; these are the environments where that
    # guard is meant to hold.
    condition     = contains(["staging", "production"], var.environment)
    error_message = "environment must be staging or production; development runs on docker compose."
  }
}

variable "region" {
  description = "AWS region for every resource, including the Bedrock endpoint the service calls."
  type        = string
  default     = "us-east-1"
}

variable "vpc_cidr" {
  description = "CIDR of the VPC. Split into two public and two private /20s."
  type        = string
  default     = "10.40.0.0/16"
}

variable "single_nat_gateway" {
  description = <<-EOT
    One NAT gateway for both private subnets instead of one per zone. Cheaper,
    but an outage of that zone cuts the service off from Bedrock.
  EOT
  type        = bool
  default     = true
}

variable "certificate_arn" {
  description = "ACM certificate for the HTTPS listener. Required: bearer tokens never cross plain HTTP."
  type        = string

  validation {
    condition     = can(regex("^arn:aws[a-z-]*:acm:", var.certificate_arn))
    error_message = "certificate_arn must be an ACM certificate ARN."
  }
}

variable "allowed_ingress_cidrs" {
  description = "Client networks allowed to reach the load balancer."
  type        = list(string)

  validation {
    condition     = length(var.allowed_ingress_cidrs) > 0 && alltrue([for c in var.allowed_ingress_cidrs : can(cidrhost(c, 0))])
    error_message = "allowed_ingress_cidrs must be a non-empty list of CIDR blocks."
  }
}

variable "image_tag" {
  description = "Tag of the image in the ECR repository this configuration creates. Tags are immutable."
  type        = string
}

variable "cpu_architecture" {
  description = "Fargate CPU architecture; the image must be built for it."
  type        = string
  default     = "ARM64"

  validation {
    condition     = contains(["ARM64", "X86_64"], var.cpu_architecture)
    error_message = "cpu_architecture must be ARM64 or X86_64."
  }
}

variable "task_cpu" {
  description = "Fargate task CPU units."
  type        = number
  default     = 512
}

variable "task_memory" {
  description = "Fargate task memory in MiB."
  type        = number
  default     = 1024
}

variable "desired_count" {
  description = <<-EOT
    Running API tasks. Two spread across zones survive the loss of one. Zero is
    for the first apply, before an image and the API credentials exist.
  EOT
  type        = number
  default     = 2

  validation {
    condition     = var.desired_count >= 0
    error_message = "desired_count must not be negative."
  }
}

variable "llm_model" {
  description = "Bedrock model ID the service calls (EAP_LLM_MODEL). The task role may invoke this model and no other."
  type        = string
}

variable "auto_approve_up_to" {
  description = "Highest tool risk the agent runs unattended (EAP_AGENT_AUTO_APPROVE_UP_TO)."
  type        = string
  default     = "read"

  validation {
    condition     = contains(["read", "write", "critical"], var.auto_approve_up_to)
    error_message = "auto_approve_up_to must be read, write or critical."
  }
}

variable "db_instance_class" {
  description = "RDS instance class."
  type        = string
  default     = "db.t4g.small"
}

variable "db_max_connections" {
  description = <<-EOT
    Connections the database accepts, as configured in its parameter group (or
    the instance class default). Used only to check the connection budget below;
    db.t4g.small allows about 200.
  EOT
  type        = number
  default     = 200
}

variable "db_pool_max_size" {
  description = "Connection pool ceiling per API task (EAP_DATABASE_POOL_MAX_SIZE)."
  type        = number
  default     = 10
}

variable "db_multi_az" {
  description = "Standby replica in a second zone, with automatic failover."
  type        = bool
  default     = true
}

variable "db_password_version" {
  description = <<-EOT
    Bump to rotate the database password. The password is ephemeral: it is
    generated during apply, written to RDS and Secrets Manager, and never
    stored in Terraform state, so a change of this number is the only signal
    that a new one must be sent.
  EOT
  type        = number
  default     = 1
}

variable "deletion_protection" {
  description = "Protect the database and load balancer from deletion. Turn off only to tear down."
  type        = bool
  default     = true
}

variable "log_retention_days" {
  description = "Retention of the API's CloudWatch logs."
  type        = number
  default     = 30
}

variable "otlp_endpoint" {
  description = "OTLP/HTTP collector for traces. Null leaves tracing off."
  type        = string
  default     = null

  validation {
    # Tasks may only open 443 outbound, and spans should not cross a network in
    # the clear either.
    condition     = var.otlp_endpoint == null || startswith(coalesce(var.otlp_endpoint, "-"), "https://")
    error_message = "otlp_endpoint must be an https:// URL."
  }
}
