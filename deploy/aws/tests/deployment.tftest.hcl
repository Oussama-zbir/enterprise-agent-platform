# Applies the whole configuration against mocked providers: no AWS account, no
# credentials, no cost. What is checked is the configuration's own logic, such
# as policies, wiring, validation and guards, not AWS's behaviour. Run with
# `terraform test` from deploy/aws.

mock_provider "aws" {
  override_data {
    target = data.aws_availability_zones.available
    values = { names = ["us-east-1a", "us-east-1b", "us-east-1c"] }
  }
  override_data {
    target = data.aws_caller_identity.current
    values = { account_id = "123456789012" }
  }
  override_data {
    target = data.aws_partition.current
    values = { partition = "aws" }
  }

  # The provider validates ARN-typed arguments even under a mock, so resources
  # whose ARN feeds another resource get a well-formed one.
  mock_resource "aws_lb" {
    defaults = { arn = "arn:aws:elasticloadbalancing:us-east-1:123456789012:loadbalancer/app/eap/0123456789abcdef" }
  }
  mock_resource "aws_lb_target_group" {
    defaults = { arn = "arn:aws:elasticloadbalancing:us-east-1:123456789012:targetgroup/eap/0123456789abcdef" }
  }
  mock_resource "aws_iam_role" {
    defaults = { arn = "arn:aws:iam::123456789012:role/eap" }
  }
  mock_resource "aws_ecs_task_definition" {
    defaults = { arn = "arn:aws:ecs:us-east-1:123456789012:task-definition/eap:1" }
  }
  mock_resource "aws_ecs_cluster" {
    defaults = { arn = "arn:aws:ecs:us-east-1:123456789012:cluster/eap", id = "arn:aws:ecs:us-east-1:123456789012:cluster/eap" }
  }
  mock_resource "aws_ecr_repository" {
    defaults = {
      arn            = "arn:aws:ecr:us-east-1:123456789012:repository/eap"
      repository_url = "123456789012.dkr.ecr.us-east-1.amazonaws.com/eap"
    }
  }
  mock_resource "aws_cloudwatch_log_group" {
    defaults = { arn = "arn:aws:logs:us-east-1:123456789012:log-group:/ecs/eap" }
  }
}

mock_provider "random" {}

variables {
  certificate_arn       = "arn:aws:acm:us-east-1:123456789012:certificate/test"
  allowed_ingress_cidrs = ["203.0.113.0/24"]
  image_tag             = "1.2.3"
  llm_model             = "anthropic.claude-opus-5"
}

run "task_role_may_invoke_only_the_configured_model" {
  assert {
    condition     = length(jsondecode(aws_iam_role_policy.task.policy).Statement) == 1
    error_message = "The task role should carry exactly one statement."
  }
  assert {
    condition     = jsondecode(aws_iam_role_policy.task.policy).Statement[0].Action == "bedrock-mantle:CreateInference"
    error_message = "The task role should allow inference and nothing else."
  }
  assert {
    condition     = jsondecode(aws_iam_role_policy.task.policy).Statement[0].Condition.StringEquals["bedrock-mantle:Model"] == "anthropic.claude-opus-5"
    error_message = "Inference should be limited to var.llm_model."
  }
  assert {
    condition     = jsondecode(aws_iam_role_policy.task.policy).Statement[0].Resource == "arn:aws:bedrock-mantle:us-east-1:123456789012:project/*"
    error_message = "Inference should be limited to this account and region."
  }
}

run "roles_trust_only_ecs_acting_for_this_account" {
  assert {
    condition     = jsondecode(aws_iam_role.task.assume_role_policy).Statement[0].Condition.StringEquals["aws:SourceAccount"] == "123456789012"
    error_message = "The trust policy should pin aws:SourceAccount."
  }
}

run "execution_role_reads_exactly_the_two_injected_secrets" {
  assert {
    condition = toset([
      for s in jsondecode(aws_iam_role_policy.execution.policy).Statement : s.Sid
      if s.Action == "secretsmanager:GetSecretValue"
      ]) == toset(["InjectSecrets"]) && toset(one([
        for s in jsondecode(aws_iam_role_policy.execution.policy).Statement : s.Resource
        if s.Sid == "InjectSecrets"
    ])) == toset([aws_secretsmanager_secret.database_url.arn, aws_secretsmanager_secret.api_clients.arn])
    error_message = "Only the database URL and API client secrets should be readable."
  }
  assert {
    condition     = one([for s in jsondecode(aws_iam_role_policy.execution.policy).Statement : s.Resource if s.Sid == "PullImage"]) == aws_ecr_repository.this.arn
    error_message = "Image pulls should be limited to this repository."
  }
}

run "container_runs_the_production_configuration" {
  assert {
    condition = alltrue([
      for k, v in {
        EAP_ENVIRONMENT  = "production"
        EAP_LLM_PROVIDER = "bedrock"
        EAP_LLM_MODEL    = "anthropic.claude-opus-5"
        EAP_TASK_STORE   = "postgres"
        EAP_OTEL_ENABLED = "false"
      } : contains(jsondecode(aws_ecs_task_definition.api.container_definitions)[0].environment, { name = k, value = v })
    ])
    error_message = "The API should run in production mode on Bedrock and PostgreSQL."
  }
  assert {
    condition     = !anytrue([for e in jsondecode(aws_ecs_task_definition.api.container_definitions)[0].environment : startswith(e.name, "EAP_DEMO") || e.name == "EAP_API_CLIENTS" || e.name == "EAP_DATABASE_URL"])
    error_message = "No demo switch or credential may be a plain environment variable."
  }
  assert {
    condition = toset(jsondecode(aws_ecs_task_definition.api.container_definitions)[0].secrets) == toset([
      { name = "EAP_API_CLIENTS", valueFrom = aws_secretsmanager_secret.api_clients.arn },
      { name = "EAP_DATABASE_URL", valueFrom = aws_secretsmanager_secret.database_url.arn },
    ])
    error_message = "Credentials should be injected from Secrets Manager."
  }
  assert {
    condition     = jsondecode(aws_ecs_task_definition.api.container_definitions)[0].image == "${aws_ecr_repository.this.repository_url}:1.2.3"
    error_message = "The task should run the tagged image from this repository."
  }
}

run "container_is_hardened" {
  assert {
    condition = alltrue([
      for c in concat(
        jsondecode(aws_ecs_task_definition.api.container_definitions),
        jsondecode(aws_ecs_task_definition.schema.container_definitions),
      ) : c.readonlyRootFilesystem && c.user == "10001" && c.linuxParameters.capabilities.drop == ["ALL"]
    ])
    error_message = "Both containers should be read-only, non-root and without capabilities."
  }
  assert {
    condition     = aws_ecs_task_definition.schema.task_role_arn == null || aws_ecs_task_definition.schema.task_role_arn == ""
    error_message = "The schema task needs no AWS permissions and should get none."
  }
  assert {
    condition     = aws_ecr_repository.this.image_tag_mutability == "IMMUTABLE"
    error_message = "Image tags should be immutable."
  }
}

run "database_password_never_enters_state" {
  assert {
    condition     = aws_db_instance.this.password == null && aws_db_instance.this.password_wo == null
    error_message = "The database password should be write-only."
  }
  assert {
    condition     = aws_secretsmanager_secret_version.database_url.secret_string == null && aws_secretsmanager_secret_version.database_url.secret_string_wo == null
    error_message = "The connection string should be write-only."
  }
  assert {
    condition     = aws_db_instance.this.password_wo_version == aws_secretsmanager_secret_version.database_url.secret_string_wo_version
    error_message = "A rotation must reach RDS and the secret together."
  }
}

run "database_is_private_and_encrypted" {
  assert {
    condition     = !aws_db_instance.this.publicly_accessible && aws_db_instance.this.storage_encrypted
    error_message = "The database should be private and encrypted at rest."
  }
  assert {
    condition     = one(aws_db_parameter_group.this.parameter).name == "rds.force_ssl" && one(aws_db_parameter_group.this.parameter).value == "1"
    error_message = "The database should refuse unencrypted connections."
  }
  assert {
    condition     = toset(aws_db_subnet_group.this.subnet_ids) == toset([for s in aws_subnet.private : s.id])
    error_message = "The database should live in the private subnets."
  }
}

run "each_tier_admits_only_the_one_before_it" {
  assert {
    condition     = aws_vpc_security_group_ingress_rule.db_from_api.referenced_security_group_id == aws_security_group.api.id
    error_message = "The database should admit the API tasks only."
  }
  assert {
    condition     = aws_vpc_security_group_ingress_rule.api_from_alb.referenced_security_group_id == aws_security_group.alb.id
    error_message = "The API tasks should admit the load balancer only."
  }
  assert {
    condition     = alltrue([for r in aws_vpc_security_group_ingress_rule.alb_https : r.from_port == 443 && r.to_port == 443])
    error_message = "Clients should reach the load balancer on 443 only."
  }
  assert {
    condition     = !aws_ecs_service.api.network_configuration[0].assign_public_ip
    error_message = "Tasks should have no public address."
  }
}

run "load_balancer_speaks_tls_only" {
  assert {
    condition     = aws_lb_listener.https.protocol == "HTTPS" && startswith(aws_lb_listener.https.ssl_policy, "ELBSecurityPolicy-TLS13")
    error_message = "The listener should be HTTPS with a TLS 1.3 policy."
  }
  assert {
    condition     = aws_lb.this.drop_invalid_header_fields
    error_message = "Malformed headers should be dropped at the edge."
  }
}

run "deployments_roll_back_on_failure" {
  assert {
    condition     = aws_ecs_service.api.deployment_circuit_breaker[0].enable && aws_ecs_service.api.deployment_circuit_breaker[0].rollback
    error_message = "A failing release should roll back automatically."
  }
}

run "one_nat_gateway_by_default" {
  assert {
    condition     = length(aws_nat_gateway.this) == 1
    error_message = "single_nat_gateway should create one NAT gateway."
  }
  assert {
    condition     = length(aws_subnet.private) == 2 && length(aws_subnet.public) == 2
    error_message = "Two zones should be used even when the region has more."
  }
}

run "one_nat_gateway_per_zone_when_asked" {
  variables {
    single_nat_gateway = false
  }
  assert {
    condition     = length(aws_nat_gateway.this) == 2
    error_message = "Each zone should get its own NAT gateway."
  }
  assert {
    condition     = toset([for rt in aws_route_table.private : one(rt.route).nat_gateway_id]) == toset([for n in aws_nat_gateway.this : n.id])
    error_message = "Each private subnet should route through its own zone's NAT gateway."
  }
}

run "tracing_is_wired_when_a_collector_is_given" {
  variables {
    otlp_endpoint = "https://otel.example.internal:443"
  }
  assert {
    condition = (
      contains(jsondecode(aws_ecs_task_definition.api.container_definitions)[0].environment, { name = "EAP_OTEL_ENABLED", value = "true" })
      && contains(jsondecode(aws_ecs_task_definition.api.container_definitions)[0].environment, { name = "OTEL_EXPORTER_OTLP_ENDPOINT", value = "https://otel.example.internal:443" })
    )
    error_message = "A collector endpoint should switch tracing on."
  }
}

run "connection_budget_is_enforced" {
  command = plan
  variables {
    desired_count    = 10
    db_pool_max_size = 10
  }
  expect_failures = [aws_ecs_service.api]
}

run "first_apply_may_start_no_tasks" {
  command = plan
  variables {
    desired_count = 0
  }
}

run "development_is_not_a_cloud_environment" {
  command = plan
  variables {
    environment = "development"
  }
  expect_failures = [var.environment]
}

run "plaintext_trace_export_is_refused" {
  command = plan
  variables {
    otlp_endpoint = "http://collector:4318"
  }
  expect_failures = [var.otlp_endpoint]
}

run "certificate_must_be_an_acm_arn" {
  command = plan
  variables {
    certificate_arn = "not-an-arn"
  }
  expect_failures = [var.certificate_arn]
}
