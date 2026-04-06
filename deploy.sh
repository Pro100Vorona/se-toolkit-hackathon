#!/usr/bin/env bash
set -e

echo "🚀 Term Explainer — Deploy Script"

# Check Docker
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Install with: curl -fsSL https://get.docker.com | sh"
    exit 1
fi

if ! command -v docker compose &> /dev/null; then
    echo "❌ Docker Compose plugin is not installed."
    exit 1
fi

# Check .env file
if [ ! -f .env ]; then
    echo "⚠️  .env file not found. Copying from .env.example..."
    cp .env.example .env
    echo "📝 Please edit .env and add your OPENROUTER_API_KEY, then run this script again."
    exit 1
fi

# Check API key
if grep -q "^OPENROUTER_API_KEY=$" .env; then
    echo "❌ OPENROUTER_API_KEY is empty. Please set it in .env"
    exit 1
fi

echo "📦 Building and starting containers..."
docker compose down --remove-orphans
docker compose up -d --build

echo ""
echo "✅ Term Explainer is running!"
echo "   Frontend: http://localhost:80"
echo "   API:      http://localhost:8000/docs"
echo ""
echo "   To view logs: docker compose logs -f"
echo "   To stop:      docker compose down"
