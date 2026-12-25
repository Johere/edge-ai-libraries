#!/bin/bash

# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Multi-level Video Understanding Docker Setup Script

# Service port
SERVICE_PORT=${SERVICE_PORT:-8192}

# Define color codes
RED='\033[0;31m'
NC='\033[0m'

# Default values
BUILD_IMAGE=false
UP_CONTAINERS=true
DOWN_CONTAINERS=false
LIGHT_MODE=false
DOCKER_DIR="$(dirname "$0")/docker"

# Display help information
show_help() {
  echo "Multi-level Video Understanding Docker Setup Script"
  echo ""
  echo "Usage: $0 [options]"
  echo ""
  echo "Options:"
  echo "  --prod                End-to-end: start all services (model-serving + multilevel-video-understanding)"
  echo "  --light               Skip model-serving; recreate and restart all other services"
  echo "  --build               Build production Docker image only"
  echo "  --build-prod          Build and then run production Docker images"
  echo "  --down                Stop and remove all containers, networks, and volumes"
  echo "  -h, --help            Show this help message"
  echo ""
  echo "Examples:"
  echo "  $0                    End-to-end: start all services (default)"
  echo "  $0 --prod             End-to-end: start all services"
  echo "  $0 --light            Leave model-serving untouched; restart all other services"
  echo "  $0 --build            Build production Docker image only"
  echo "  $0 --build-prod       Build and then run production Docker images"
  echo "  $0 --down             Stop and remove all containers"
  echo ""
}

# Parse command-line arguments
while [[ $# -gt 0 ]]; do
  case "$1" in
    --build-prod)
      BUILD_IMAGE=true
      UP_CONTAINERS=true
      DOWN_CONTAINERS=false
      shift
      ;;
    --build)
      BUILD_IMAGE=true
      UP_CONTAINERS=false
      DOWN_CONTAINERS=false
      shift
      ;;
    --prod)
      BUILD_IMAGE=false
      UP_CONTAINERS=true
      DOWN_CONTAINERS=false
      shift
      ;;
    --light)
      BUILD_IMAGE=false
      UP_CONTAINERS=true
      DOWN_CONTAINERS=false
      LIGHT_MODE=true
      shift
      ;;
    --down)
      BUILD_IMAGE=false
      UP_CONTAINERS=false
      DOWN_CONTAINERS=true
      shift
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
    *)
      echo -e "${RED}Unknown option: $1${NC}"
      show_help
      exit 1
      ;;
  esac
done

echo "==== Multi-level Video Understanding Docker Setup ===="

export PROJECT_NAME=${PROJECT_NAME:-}

# If REGISTRY_URL is set, ensure it ends with a trailing slash
REGISTRY_URL=${REGISTRY_URL:-}
[[ -n "$REGISTRY_URL" ]] && REGISTRY_URL="${REGISTRY_URL%/}/"

# If PROJECT_NAME is set, ensure it ends with a trailing slash
[[ -n "$PROJECT_NAME" ]] && PROJECT_NAME="${PROJECT_NAME%/}/"

export REGISTRY="${REGISTRY_URL}${PROJECT_NAME}"
echo "Using Registry : ${REGISTRY}"

TARGET_IMAGE_NAME=${REGISTRY:-}multilevel-video-understanding:${TAG:-latest}

cd "$DOCKER_DIR" || { echo -e "${RED}Error: Could not navigate to docker directory!${NC}"; exit 1; }

DOCKER_CMD="docker compose -f compose.yaml"
ENVIRONMENT="production"
echo "Using $ENVIRONMENT environment configuration..."

# Handle docker image build
if [ "$BUILD_IMAGE" = true ]; then
  echo "Building Docker image for $ENVIRONMENT environment (--no-cache)..."
  $DOCKER_CMD build --no-cache
  # echo "Building Docker image for $ENVIRONMENT environment"
  # $DOCKER_CMD build
  echo "==== Build complete! ===="
fi

# Handle container startup
if [ "$UP_CONTAINERS" = true ]; then
  if docker image inspect "$TARGET_IMAGE_NAME" >/dev/null 2>&1; then
    if [ "$LIGHT_MODE" = true ]; then
      # Always leave model-serving untouched, regardless of its health or location.
      # Enumerate services so Redis and any enabled workers are restarted too.
      SERVICES=$($DOCKER_CMD config --services)
      LIGHT_SERVICES=()
      while IFS= read -r service; do
        if [[ -n "$service" && "$service" != "model-serving" ]]; then
          LIGHT_SERVICES+=("$service")
        fi
      done <<< "$SERVICES"
      if [[ ${#LIGHT_SERVICES[@]} -eq 0 ]]; then
        echo "Error: No services other than model-serving are configured."
        exit 1
      fi
      echo "Leaving model-serving untouched; recreating and restarting: ${LIGHT_SERVICES[*]}"
      # --no-deps prevents the microservice's dependency from starting model-serving.
      # --force-recreate restarts existing services and applies configuration changes.
      $DOCKER_CMD up -d --no-deps --force-recreate "${LIGHT_SERVICES[@]}"
    else
      # Default (end-to-end): bring up the bundled serving + microservice together.
      echo "Starting all services for $ENVIRONMENT environment..."
      echo "(model download, loading and profiling can take 30+ minutes)"
      $DOCKER_CMD up -d
    fi
    echo "==== Setup complete! ===="
    echo "Multi-level Video Understanding service is running at http://localhost:${SERVICE_PORT}/v1"
    echo "API documentation available at http://localhost:${SERVICE_PORT}/docs"
    echo "To stop the service: $0 --down"
  else
    echo "Error: $TARGET_IMAGE_NAME not exists!"
    echo "To build the docker image: $0 --build"
    exit 1
  fi
fi

# Handle container shutdown
if [ "$DOWN_CONTAINERS" = true ]; then
  echo "Stopping and removing $ENVIRONMENT containers..."
  $DOCKER_CMD down
  echo "==== Containers stopped and removed! ===="
fi

# Display configuration for build or run operations
echo "Configuration:"
echo "- IMAGE REGISTRY: $REGISTRY"
