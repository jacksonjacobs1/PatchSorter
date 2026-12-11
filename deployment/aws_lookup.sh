#!/usr/bin/env bash
# Looks up the AWS values for ray_cluster_launcher_config.yaml.
# Read-only: it lists things and creates nothing.
#
#   bash aws_lookup.sh                      # uses your default AWS profile
#   AWS_PROFILE=<profile> bash aws_lookup.sh
set -euo pipefail

# AWS CLI v2 sends output to a pager (less) by default, which stops after
# each command. Turn it off so every section prints in one go.
export AWS_PAGER=""

REGION="${AWS_REGION:-us-east-1}"    # must match provider.region
INSTANCE_TYPE=g4dn.2xlarge           # must match InstanceType

section() { printf '\n== %s\n' "$*"; }

section "Account you're logged into"
aws sts get-caller-identity --query '[Account, Arn]' --output text

section "ImageId: latest Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)"
aws ssm get-parameter --region "$REGION" \
    --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
    --query Parameter.Value --output text

section "Availability zones that offer $INSTANCE_TYPE"
aws ec2 describe-instance-type-offerings --region "$REGION" \
    --location-type availability-zone \
    --filters "Name=instance-type,Values=$INSTANCE_TYPE" \
    --query 'InstanceTypeOfferings[].Location' --output text

section "SubnetIds: pick one in a zone listed above (PublicIP=False means private)"
aws ec2 describe-subnets --region "$REGION" \
    --query 'Subnets[].{Subnet: SubnetId, Zone: AvailabilityZone, VPC: VpcId, CIDR: CidrBlock, PublicIP: MapPublicIpOnLaunch, Name: Tags[?Key==`Name`] | [0].Value}' \
    --output table

section "GroupName: reuse one in the subnet's VPC, or choose a new name and Ray creates it"
aws ec2 describe-security-groups --region "$REGION" \
    --query 'SecurityGroups[].{Name: GroupName, Id: GroupId, VPC: VpcId}' \
    --output table

section "KeyName: existing key pairs (or delete KeyName/ssh_private_key and Ray makes one)"
aws ec2 describe-key-pairs --region "$REGION" \
    --query 'KeyPairs[].{Name: KeyName, Type: KeyType}' --output table

section "GPU quota: vCPUs for On-Demand G and VT instances (3 x $INSTANCE_TYPE needs 24)"
aws service-quotas get-service-quota --region "$REGION" \
    --service-code ec2 --quota-code L-DB2E81BA \
    --query Quota.Value --output text \
    || echo "Couldn't read the quota. Check Service Quotas > Amazon EC2 in the console."