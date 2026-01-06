#!/bin/bash

# Resume Parser API Deployment Script
# This script helps you deploy your resume parser to various platforms

echo "🚀 Resume Parser API Deployment Script"
echo "======================================"

# Check if git is initialized
if [ ! -d ".git" ]; then
    echo "📁 Initializing git repository..."
    git init
    git add .
    git commit -m "Initial commit"
    echo "✅ Git repository initialized"
fi

# Check current branch
CURRENT_BRANCH=$(git branch --show-current)
echo "🌿 Current branch: $CURRENT_BRANCH"

# Function to deploy to Render
deploy_render() {
    echo "🎯 Deploying to Render..."
    echo "1. Go to https://render.com"
    echo "2. Sign up/Login with GitHub"
    echo "3. Click 'New +' and select 'Web Service'"
    echo "4. Connect your GitHub repository"
    echo "5. Render will auto-detect the configuration from render.yaml"
    echo "6. Click 'Create Web Service'"
    echo ""
    echo "Your app will be deployed to: https://your-app-name.onrender.com"
}

# Function to deploy to Railway
deploy_railway() {
    echo "🚂 Deploying to Railway..."
    echo "1. Go to https://railway.app"
    echo "2. Sign up/Login with GitHub"
    echo "3. Click 'New Project'"
    echo "4. Select 'Deploy from GitHub repo'"
    echo "5. Select your repository"
    echo "6. Railway will auto-detect Python and deploy"
    echo ""
    echo "Your app will be deployed to: https://your-app-name.railway.app"
}

# Function to deploy to Heroku
deploy_heroku() {
    echo "🦸 Deploying to Heroku..."
    
    # Check if Heroku CLI is installed
    if ! command -v heroku &> /dev/null; then
        echo "❌ Heroku CLI not found. Please install it first:"
        echo "   macOS: brew tap heroku/brew && brew install heroku"
        echo "   Windows: Download from https://devcenter.heroku.com/articles/heroku-cli"
        return 1
    fi
    
    # Check if logged in
    if ! heroku auth:whoami &> /dev/null; then
        echo "🔐 Please login to Heroku:"
        heroku login
    fi
    
    # Create app
    echo "📱 Creating Heroku app..."
    heroku create resume-parser-api-$(date +%s)
    
    # Deploy
    echo "🚀 Deploying to Heroku..."
    git push heroku $CURRENT_BRANCH:main
    
    echo "✅ Deployed to Heroku!"
    echo "Your app URL: https://your-app-name.herokuapp.com"
}

# Function to build and test Docker
test_docker() {
    echo "🐳 Testing Docker build..."
    
    # Build image
    echo "🔨 Building Docker image..."
    docker build -t resume-parser-api .
    
    if [ $? -eq 0 ]; then
        echo "✅ Docker build successful!"
        echo "🧪 Testing Docker container..."
        docker run -d -p 8000:8000 --name resume-parser-test resume-parser-api
        
        # Wait for container to start
        sleep 5
        
        # Test health endpoint
        if curl -f http://localhost:8000/health &> /dev/null; then
            echo "✅ Docker container is running!"
            echo "🌐 Test your API at: http://localhost:8000"
            echo "📚 API docs at: http://localhost:8000/docs"
        else
            echo "❌ Docker container failed to start properly"
        fi
        
        # Clean up
        docker stop resume-parser-test
        docker rm resume-parser-test
    else
        echo "❌ Docker build failed!"
    fi
}

# Function to show deployment options
show_options() {
    echo ""
    echo "🎯 Choose your deployment platform:"
    echo "1) Render (Recommended for beginners)"
    echo "2) Railway (Good free tier)"
    echo "3) Heroku (Paid, but reliable)"
    echo "4) Test Docker locally"
    echo "5) Show all options"
    echo "6) Exit"
    echo ""
    read -p "Enter your choice (1-6): " choice
    
    case $choice in
        1)
            deploy_render
            ;;
        2)
            deploy_railway
            ;;
        3)
            deploy_heroku
            ;;
        4)
            test_docker
            ;;
        5)
            echo ""
            echo "📋 All Deployment Options:"
            echo "=========================="
            deploy_render
            echo ""
            deploy_railway
            echo ""
            echo "🦸 Heroku (Paid):"
            echo "1. Install Heroku CLI"
            echo "2. Run: heroku login"
            echo "3. Run: heroku create your-app-name"
            echo "4. Run: git push heroku main"
            echo ""
            echo "🐳 Docker:"
            echo "1. Run: docker build -t resume-parser-api ."
            echo "2. Run: docker run -p 8000:8000 resume-parser-api"
            echo ""
            echo "☁️ Other Cloud Platforms:"
            echo "- Google Cloud Run: gcloud run deploy"
            echo "- AWS ECS: Use AWS Console"
            echo "- Azure Container Instances: Use Azure CLI"
            ;;
        6)
            echo "👋 Goodbye!"
            exit 0
            ;;
        *)
            echo "❌ Invalid choice. Please try again."
            show_options
            ;;
    esac
}

# Main script
echo ""
echo "📋 Available files for deployment:"
echo "✅ main.py - FastAPI application"
echo "✅ requirements.txt - Python dependencies"
echo "✅ Dockerfile - Docker configuration"
echo "✅ render.yaml - Render deployment config"
echo "✅ Procfile - Heroku deployment config"
echo "✅ frontend/index.html - Web interface"
echo "✅ .dockerignore - Docker ignore file"
echo ""

# Check if all required files exist
required_files=("main.py" "requirements.txt" "Dockerfile" "render.yaml" "Procfile" "frontend/index.html")
missing_files=()

for file in "${required_files[@]}"; do
    if [ ! -f "$file" ]; then
        missing_files+=("$file")
    fi
done

if [ ${#missing_files[@]} -ne 0 ]; then
    echo "⚠️  Missing files:"
    for file in "${missing_files[@]}"; do
        echo "   - $file"
    done
    echo ""
    echo "Please ensure all files are present before deploying."
    exit 1
fi

echo "✅ All required files are present!"
echo ""

# Show deployment options
show_options

echo ""
echo "🎉 Deployment script completed!"
echo "📚 For detailed instructions, see DEPLOYMENT.md" 