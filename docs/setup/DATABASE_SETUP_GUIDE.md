# PostgreSQL with PGVector Setup Guide

This guide will help you set up PostgreSQL with PGVector extension using either Neon or Supabase.

## Option 1: Neon (Recommended)

Neon is a serverless PostgreSQL platform that supports PGVector out of the box.

### Steps:

1. **Create a Neon Account**
   - Go to [https://neon.tech](https://neon.tech)
   - Sign up for a free account
   - Create a new project

2. **Get Your Connection String**
   - In your Neon dashboard, go to your project
   - Click on "Connection Details"
   - Copy the connection string (it looks like):
     ```
     postgresql://username:password@ep-xxx-xxx.us-east-2.aws.neon.tech/neondb?sslmode=require
     ```

3. **Enable PGVector**
   - PGVector is available by default in Neon
   - No additional setup required

## Option 2: Supabase

Supabase provides PostgreSQL with built-in PGVector support.

### Steps:

1. **Create a Supabase Account**
   - Go to [https://supabase.com](https://supabase.com)
   - Sign up for a free account
   - Create a new project

2. **Get Your Connection String**
   - In your Supabase dashboard, go to Settings > Database
   - Copy the connection string from "Connection string" section
   - It looks like:
     ```
     postgresql://postgres:password@db.xxx.supabase.co:5432/postgres
     ```

3. **Enable PGVector**
   - Go to the SQL Editor in your Supabase dashboard
   - Run: `CREATE EXTENSION IF NOT EXISTS vector;`
   - Or it may already be enabled by default

## Option 3: Local PostgreSQL (Development Only)

For local development, you can install PostgreSQL with PGVector locally.

### Steps:

1. **Install PostgreSQL**
   - Download from [https://www.postgresql.org/download/](https://www.postgresql.org/download/)
   - Install with default settings

2. **Install PGVector**
   - Follow instructions at [https://github.com/pgvector/pgvector](https://github.com/pgvector/pgvector)
   - Or use Docker: `docker run -d --name postgres-pgvector -p 5432:5432 -e POSTGRES_PASSWORD=password pgvector/pgvector:pg16`

3. **Connection String**
   ```
   postgresql://postgres:password@localhost:5432/postgres
   ```

## Update Your .env File

Once you have your connection string, update the `.env` file:

```bash
# Replace this line:
DATABASE_URL=postgresql://user:password@host:5432/database

# With your actual connection string:
DATABASE_URL=postgresql://your_username:your_password@your_host:5432/your_database
```

## Test Your Connection

Run the setup script to test your connection:

```bash
# Activate virtual environment
venv\Scripts\activate  # Windows
# or
source venv/bin/activate  # Linux/Mac

# Run the setup script
python scripts/setup/setup_database.py
```

## Troubleshooting

### Common Issues:

1. **Connection Timeout**
   - Check if your IP is whitelisted in Neon/Supabase dashboard
   - Verify the connection string is correct

2. **Authentication Failed**
   - Double-check username and password
   - Ensure special characters in password are URL-encoded

3. **PGVector Extension Not Found**
   - For Supabase: Enable the extension in the dashboard
   - For Neon: Should be available by default
   - For local: Install pgvector extension

4. **SSL Issues**
   - Add `?sslmode=require` to your connection string
   - Or `?sslmode=disable` for local development

## Next Steps

After successful setup:
1. The setup script will enable PGVector extension
2. You can proceed to Task 3: Create database schema and tables
3. Your database is ready for the RAG system implementation