data "aws_caller_identity" "current" {}
data "aws_partition" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  partition  = data.aws_partition.current.partition

  # Policies are built with jsonencode rather than aws_iam_policy_document so
  # that `terraform test` can assert on their content under a mocked provider.
  ecs_assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ecs-tasks.amazonaws.com" }
      Action    = "sts:AssumeRole"
      # Only ECS acting for this account may assume the roles (confused deputy).
      Condition = { StringEquals = { "aws:SourceAccount" = local.account_id } }
    }]
  })

  # What ECS itself needs to start a task: pull this image, write to this log
  # group, and read these two secrets into the container's environment. The
  # application never holds these permissions.
  execution_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "EcrAuth"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*"
      },
      {
        Sid      = "PullImage"
        Effect   = "Allow"
        Action   = ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
        Resource = aws_ecr_repository.this.arn
      },
      {
        Sid      = "WriteLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = "${aws_cloudwatch_log_group.api.arn}:*"
      },
      {
        Sid    = "InjectSecrets"
        Effect = "Allow"
        Action = "secretsmanager:GetSecretValue"
        Resource = [
          aws_secretsmanager_secret.database_url.arn,
          aws_secretsmanager_secret.api_clients.arn,
        ]
      },
    ]
  })

  # What the application may do with AWS credentials: call the one configured
  # model through Bedrock's Anthropic-compatible endpoint, which the SDK signs
  # as the `bedrock-mantle` service. A prompt-injected agent that somehow got
  # hold of these credentials could spend tokens on this model and nothing else.
  task_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Sid      = "InvokeConfiguredModel"
      Effect   = "Allow"
      Action   = "bedrock-mantle:CreateInference"
      Resource = "arn:${local.partition}:bedrock-mantle:${var.region}:${local.account_id}:project/*"
      Condition = {
        StringEquals = { "bedrock-mantle:Model" = var.llm_model }
      }
    }]
  })
}

resource "aws_iam_role" "execution" {
  name               = "${var.name}-ecs-execution"
  assume_role_policy = local.ecs_assume_role_policy
}

resource "aws_iam_role_policy" "execution" {
  name   = "start-task"
  role   = aws_iam_role.execution.id
  policy = local.execution_policy
}

resource "aws_iam_role" "task" {
  name               = "${var.name}-ecs-task"
  assume_role_policy = local.ecs_assume_role_policy
}

resource "aws_iam_role_policy" "task" {
  name   = "invoke-model"
  role   = aws_iam_role.task.id
  policy = local.task_policy
}
