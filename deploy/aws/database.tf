# The password is ephemeral: generated during apply, sent to RDS and to the
# connection-string secret as write-only attributes, and never written to state
# or plan files. Neither resource can read it back, so rotation is explicit:
# bump var.db_password_version and both receive a new one in the same apply.
ephemeral "random_password" "db" {
  length = 40
  # URL-safe, because it is embedded in the DSN the application parses.
  special = false
}

resource "aws_db_subnet_group" "this" {
  name       = var.name
  subnet_ids = [for s in aws_subnet.private : s.id]
}

resource "aws_db_parameter_group" "this" {
  name   = "${var.name}-postgres17"
  family = "postgres17"

  # The default for PostgreSQL 15+ on RDS, pinned so a parameter group swap
  # cannot quietly allow plaintext connections.
  parameter {
    name  = "rds.force_ssl"
    value = "1"
  }
}

resource "aws_db_instance" "this" {
  identifier     = var.name
  engine         = "postgres"
  engine_version = "17"
  instance_class = var.db_instance_class

  db_name             = local.db_name
  username            = local.db_username
  password_wo         = ephemeral.random_password.db.result
  password_wo_version = var.db_password_version

  allocated_storage     = 20
  max_allocated_storage = 100
  storage_type          = "gp3"
  storage_encrypted     = true

  db_subnet_group_name   = aws_db_subnet_group.this.name
  parameter_group_name   = aws_db_parameter_group.this.name
  vpc_security_group_ids = [aws_security_group.db.id]
  publicly_accessible    = false
  multi_az               = var.db_multi_az

  backup_retention_period    = 7
  copy_tags_to_snapshot      = true
  auto_minor_version_upgrade = true
  deletion_protection        = var.deletion_protection
  skip_final_snapshot        = !var.deletion_protection
  final_snapshot_identifier  = var.deletion_protection ? "${var.name}-final" : null
}

# The application takes one DSN (EAP_DATABASE_URL), so the secret holds the
# whole URL rather than RDS's username/password JSON. sslmode=require encrypts
# the connection; it does not verify the server certificate (see README.md).
resource "aws_secretsmanager_secret" "database_url" {
  name                    = "${var.name}/database-url"
  description             = "EAP_DATABASE_URL for the API and the schema task."
  recovery_window_in_days = 7
}

resource "aws_secretsmanager_secret_version" "database_url" {
  secret_id                = aws_secretsmanager_secret.database_url.id
  secret_string_wo         = "postgresql://${local.db_username}:${ephemeral.random_password.db.result}@${aws_db_instance.this.address}:5432/${local.db_name}?sslmode=require"
  secret_string_wo_version = var.db_password_version
}

# Bearer credentials (EAP_API_CLIENTS). Terraform creates the secret but never a
# value: tokens are issued out of band, so they exist in neither this repository
# nor its state. See README.md for the put-secret-value step.
resource "aws_secretsmanager_secret" "api_clients" {
  name                    = "${var.name}/api-clients"
  description             = "EAP_API_CLIENTS: JSON list of {subject, token, scopes}."
  recovery_window_in_days = 7
}
