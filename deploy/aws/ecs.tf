locals {
  container_port       = 8000
  stop_timeout_seconds = 120 # the Fargate maximum
  db_name              = "eap"
  db_username          = "eap"
  image                = "${aws_ecr_repository.this.repository_url}:${var.image_tag}"

  # Everything here is configuration, not credentials: the two secrets arrive
  # through `secrets` below and never appear in the task definition.
  environment = merge(
    {
      EAP_ENVIRONMENT                     = var.environment
      EAP_LOG_LEVEL                       = "INFO"
      EAP_TASK_STORE                      = "postgres"
      EAP_DATABASE_POOL_MAX_SIZE          = tostring(var.db_pool_max_size)
      EAP_LLM_PROVIDER                    = "bedrock"
      EAP_LLM_MODEL                       = var.llm_model
      EAP_AWS_REGION                      = var.region
      EAP_AGENT_AUTO_APPROVE_UP_TO        = var.auto_approve_up_to
      EAP_APPROVAL_REQUIRES_SECOND_PERSON = "true"
      EAP_OTEL_ENABLED                    = var.otlp_endpoint == null ? "false" : "true"
    },
    var.otlp_endpoint == null ? {} : { OTEL_EXPORTER_OTLP_ENDPOINT = var.otlp_endpoint },
  )

  secrets = {
    EAP_DATABASE_URL = aws_secretsmanager_secret.database_url.arn
    EAP_API_CLIENTS  = aws_secretsmanager_secret.api_clients.arn
  }

  log_configuration = {
    logDriver = "awslogs"
    options = {
      awslogs-group         = aws_cloudwatch_log_group.api.name
      awslogs-region        = var.region
      awslogs-stream-prefix = "api"
    }
  }

  # A rolling deployment runs old and new tasks side by side (maximum 200%),
  # each with its own pool; a few connections stay free for the schema task and
  # an operator's psql session.
  peak_db_connections = 2 * var.desired_count * var.db_pool_max_size + 10
}

resource "aws_ecr_repository" "this" {
  name = var.name

  # A tag names one image forever, so the task definition's image reference is
  # exactly what runs, and a rollback redeploys the same bytes.
  image_tag_mutability = "IMMUTABLE"

  image_scanning_configuration {
    scan_on_push = true
  }
}

resource "aws_ecr_lifecycle_policy" "this" {
  repository = aws_ecr_repository.this.name

  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 20 most recent images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 20
      }
      action = { type = "expire" }
    }]
  })
}

resource "aws_cloudwatch_log_group" "api" {
  name              = "/ecs/${var.name}"
  retention_in_days = var.log_retention_days
}

resource "aws_ecs_cluster" "this" {
  name = var.name

  setting {
    name  = "containerInsights"
    value = "enabled"
  }
}

resource "aws_ecs_task_definition" "api" {
  family                   = "${var.name}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.task_cpu
  memory                   = var.task_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = var.cpu_architecture
  }

  container_definitions = jsonencode([{
    name      = "api"
    image     = local.image
    essential = true

    portMappings = [{ containerPort = local.container_port, protocol = "tcp" }]
    environment  = [for k in sort(keys(local.environment)) : { name = k, value = local.environment[k] }]
    secrets      = [for k in sort(keys(local.secrets)) : { name = k, valueFrom = local.secrets[k] }]

    # The image writes nothing at runtime (bytecode caching is off in the
    # Dockerfile), so the filesystem can be read-only.
    readonlyRootFilesystem = true
    user                   = "10001"
    linuxParameters        = { capabilities = { drop = ["ALL"] } }

    stopTimeout      = local.stop_timeout_seconds
    logConfiguration = local.log_configuration
  }])
}

# DDL stays out of service startup, as in docker-compose.yml: this one-off task
# creates the schema and exits. Run it after the first apply and after any
# release that changes the schema; `schema_task_command` prints the invocation.
resource "aws_ecs_task_definition" "schema" {
  family                   = "${var.name}-schema"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 256
  memory                   = 512
  execution_role_arn       = aws_iam_role.execution.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = var.cpu_architecture
  }

  container_definitions = jsonencode([{
    name      = "schema"
    image     = local.image
    essential = true
    command   = ["python", "-m", "enterprise_agent_platform.tasks.postgres"]

    secrets = [{ name = "EAP_DATABASE_URL", valueFrom = aws_secretsmanager_secret.database_url.arn }]

    readonlyRootFilesystem = true
    user                   = "10001"
    linuxParameters        = { capabilities = { drop = ["ALL"] } }
    logConfiguration = merge(local.log_configuration, {
      options = merge(local.log_configuration.options, { awslogs-stream-prefix = "schema" })
    })
  }])
}

resource "aws_ecs_service" "api" {
  name            = "api"
  cluster         = aws_ecs_cluster.this.id
  task_definition = aws_ecs_task_definition.api.arn
  desired_count   = var.desired_count
  launch_type     = "FARGATE"

  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
  health_check_grace_period_seconds  = 30

  # A release whose tasks never pass the health check is rolled back to the
  # last task definition that did, instead of cycling forever.
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = [for s in aws_subnet.private : s.id]
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = false
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = local.container_port
  }

  lifecycle {
    precondition {
      condition     = local.peak_db_connections <= var.db_max_connections
      error_message = "A rolling deployment could open ${local.peak_db_connections} database connections (2 x desired_count x db_pool_max_size + 10) but the database accepts ${var.db_max_connections}. Lower db_pool_max_size or desired_count, or use a larger instance class."
    }
  }

  depends_on = [aws_lb_listener.https]
}
