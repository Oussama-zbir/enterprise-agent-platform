resource "aws_lb" "this" {
  name               = var.name
  load_balancer_type = "application"
  subnets            = [for s in aws_subnet.public : s.id]
  security_groups    = [aws_security_group.alb.id]

  drop_invalid_header_fields = true
  enable_deletion_protection = var.deletion_protection

  # POST /tasks/{id}/run holds the request open for the whole agent run: up to
  # EAP_AGENT_MAX_STEPS model calls, each with its own timeout and retries. The
  # default 60 s would cut long runs off at the load balancer while the task
  # carried on. Background execution is the real fix (see README.md).
  idle_timeout = 300
}

resource "aws_lb_target_group" "api" {
  name        = var.name
  port        = local.container_port
  protocol    = "HTTP"
  target_type = "ip"
  vpc_id      = aws_vpc.this.id

  # Matches the container's stopTimeout: a draining task gets as long to finish
  # its in-flight runs as ECS gives it before SIGKILL.
  deregistration_delay = local.stop_timeout_seconds

  health_check {
    path                = "/health"
    matcher             = "200"
    interval            = 15
    healthy_threshold   = 2
    unhealthy_threshold = 3
  }
}

resource "aws_lb_listener" "https" {
  load_balancer_arn = aws_lb.this.arn
  port              = 443
  protocol          = "HTTPS"
  ssl_policy        = "ELBSecurityPolicy-TLS13-1-2-2021-06"
  certificate_arn   = var.certificate_arn

  default_action {
    type             = "forward"
    target_group_arn = aws_lb_target_group.api.arn
  }
}

# No port 80 listener, not even a redirect: a client that sends its bearer token
# over plain HTTP has already leaked it by the time a redirect could answer.
