# Frontend File Structure

## Main Application Files

### `frontend/index.html` - **MAIN APPLICATION FILE** ⭐
- **This is the primary frontend file**
- Served by the backend at the root route `/`
- Contains the complete Owl Hire application
- **ALWAYS use this file for frontend changes**

### `frontend/simple.html` - **LEGACY/ALTERNATIVE FILE**
- This is a secondary/alternative frontend file
- Not served by the main backend route
- May be used for testing or alternative UI
- **DO NOT use this file for main application changes**

## Backend Routing

The backend (`main.py`) serves:
- `/` → `frontend/index.html` (main application)
- `/frontend/simple.html` → `frontend/simple.html` (alternative access)

## Development Guidelines

1. **Always check which file is the main application** before making changes
2. **Primary file**: `frontend/index.html`
3. **Secondary file**: `frontend/simple.html` (only if specifically requested)
4. **When in doubt**: Use `frontend/index.html`

## Quick Check Commands

```bash
# Check which file is served at root
grep -n "frontend.*html" main.py

# Check if simple.html is referenced in routing
grep -n "simple.html" main.py
```

## File Comparison

| Feature | index.html | simple.html |
|---------|------------|-------------|
| Main Application | ✅ YES | ❌ NO |
| Job Matching | ✅ YES | ✅ YES |
| Resume Upload | ✅ YES | ✅ YES |
| Candidate View | ✅ YES | ✅ YES |
| Pipeline Management | ✅ YES | ✅ YES |
| Served at Root | ✅ YES | ❌ NO |

---

**Remember: Always work with `frontend/index.html` unless specifically told otherwise!**
