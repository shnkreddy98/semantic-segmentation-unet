output "instance_id" {
  value       = aws_instance.management.id
  description = "Use this with: aws ssm start-session --target <instance_id> --region us-east-1"
}
