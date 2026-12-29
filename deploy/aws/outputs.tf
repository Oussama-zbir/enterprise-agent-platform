output "url" {
  description = "Load balancer address. Point a DNS record covered by the certificate at it."
  value       = "https://${aws_lb.this.dns_name}"
}

output "ecr_repository_url" {
  description = "Push the image here, tagged with var.image_tag."
  value       = aws_ecr_repository.this.repository_url
}

output "api_clients_secret_arn" {
  description = "Secret to populate with EAP_API_CLIENTS before the service can start."
  value       = aws_secretsmanager_secret.api_clients.arn
}

output "log_group" {
  description = "CloudWatch log group of the API and schema tasks."
  value       = aws_cloudwatch_log_group.api.name
}

output "schema_task_command" {
  description = "Runs the one-off schema task in the private subnets."
  value = join(" ", [
    "aws ecs run-task",
    "--region ${var.region}",
    "--cluster ${aws_ecs_cluster.this.name}",
    "--task-definition ${aws_ecs_task_definition.schema.family}",
    "--launch-type FARGATE",
    "--network-configuration 'awsvpcConfiguration={subnets=[${join(",", [for s in aws_subnet.private : s.id])}],securityGroups=[${aws_security_group.api.id}],assignPublicIp=DISABLED}'",
  ])
}
