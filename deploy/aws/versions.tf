terraform {
  # 1.11 is the first release with write-only attributes, which is how the
  # database password reaches RDS and Secrets Manager without entering state.
  required_version = ">= 1.11"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.7"
    }
  }

  # State is deliberately not configured here: where it lives is a decision of
  # the account that applies this, not of the repository. See README.md for an
  # S3 backend with native lock files.
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      Application = var.name
      Environment = var.environment
      ManagedBy   = "terraform"
    }
  }
}
