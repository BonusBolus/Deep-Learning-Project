# Deep-Learning-Project-
The goal of this final project is to gain hands-on experience with deep learning models and their applica- tions to real-world problems. Specifically, you will formulate and investigate your own research question, focusing on a practical application involving a scientific problem of your choice. 

# Project setup

## Requirements
- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

## Installation

Clone the repository:

```bash
git clone <repository-url>
cd <project-folder>
```

Install the project dependencies and create the virtual environment:

```bash
uv sync --locked --all-groups
```

This automatically installs the required Python version and dependencies.

## Running the project

```bash
uv run python src/my_package/main.py
or just run in VSC if you have a .venv 
```

Or activate the virtual environment manually:

**Windows:**
```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**
```bash
source .venv/bin/activate
```

## Adding dependencies

Add packages through uv:

```bash
uv add <package-name>
```

For development dependencies:

```bash
uv add --dev <package-name>
```

Commit the updated `pyproject.toml` and `uv.lock` files.

Do not commit the `.venv` directory.