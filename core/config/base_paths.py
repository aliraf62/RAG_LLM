"""Base path utilities that don't depend on settings.

Contains only essential paths and functions that don't create circular dependencies.
All settings-dependent path operations are in paths.py.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from functools import lru_cache
from typing import Any, Dict, List, Optional, Union

class PathValidationError(Exception):
    """Raised when path validation fails."""
    pass

__all__ = [
    "PROJECT_ROOT",
    "CUSTOMERS_DIR",
    "SHARED_DIR",
    "find_project_root",
    "project_path",
    "validate_safe_path",
    "enforce_path_safety",
    "sanitize_path_component",
    "validate_customer_id",
    "PathValidationError"
]

# Core directories that don't depend on settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CUSTOMERS_DIR = PROJECT_ROOT / "customers"  # Base dir for all customer data
SHARED_DIR = PROJECT_ROOT / "shared"     # Shared resources

# Path security constants
SAFE_PATH_PATTERN = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_.-]*$')
SAFE_CUSTOMER_PATTERN = re.compile(r'^[a-zA-Z0-9][a-zA-Z0-9_-]*$')
MAX_PATH_LENGTH = 255
RESTRICTED_NAMES = {
    'CON', 'PRN', 'AUX', 'NUL', 'COM1', 'COM2', 'COM3', 'COM4',
    'COM5', 'COM6', 'COM7', 'COM8', 'COM9', 'LPT1', 'LPT2', 'LPT3',
    'LPT4', 'LPT5', 'LPT6', 'LPT7', 'LPT8', 'LPT9'
}

def validate_customer_id(customer_id: str) -> str:
    """Validate a customer ID is safe.

    Args:
        customer_id: Customer identifier to validate

    Returns:
        Validated customer ID

    Raises:
        PathValidationError: If customer ID is invalid
    """
    if not customer_id:
        raise PathValidationError("Customer ID cannot be empty")

    if not SAFE_CUSTOMER_PATTERN.fullmatch(customer_id):
        raise PathValidationError(
            f"Customer ID '{customer_id}' contains invalid characters. "
            "Must contain only letters, numbers, underscores and hyphens."
        )

    if len(customer_id) > 64:  # Reasonable limit for customer IDs
        raise PathValidationError(f"Customer ID '{customer_id}' is too long")

    return customer_id

def sanitize_path_component(component: str) -> str:
    """Sanitize a path component to make it safe."""
    if component in {".", ".."} or any(c in component for c in "/\\:"):
        raise PathValidationError("Expected a single path component")
    sanitized = re.sub(r"[^a-zA-Z0-9_.-]", "", component).replace("..", "")

    # Truncate to maximum length
    sanitized = sanitized[:MAX_PATH_LENGTH]

    # Ensure we still have a valid string
    if not SAFE_PATH_PATTERN.fullmatch(sanitized):
        raise PathValidationError(f"Path component '{component}' cannot be made safe")

    return sanitized

def validate_safe_path(
    path: Union[str, Path],
    root: Optional[Path] = None,
    allow_patterns: Optional[List[str]] = None
) -> Path:
    """Validate a path is safe and normalize it."""
    candidate = Path(path)
    if ".." in candidate.parts or candidate.anchor.startswith("\\\\"):
        raise PathValidationError("Parent traversal and Windows device paths are not allowed")
    try:
        normalized = candidate.resolve()
        # Ancestors of a caller-supplied root may contain spaces. Validate only
        # descendants, after resolving links and enforcing the original boundary.
        if root is not None:
            path_parts = normalized.relative_to(Path(root).absolute()).parts
        else:
            path_parts = normalized.parts[1:]
    except (OSError, RuntimeError, ValueError) as exc:
        raise PathValidationError("Invalid path or outside the allowed root") from exc

    # Check remaining components
    for part in path_parts:
        if part.split(".", 1)[0].upper() in RESTRICTED_NAMES:
            raise PathValidationError(f"Path contains restricted name: {part}")

        # Skip path separators
        if part in ['/', os.sep]:
            continue

        # Check if part matches any allowed patterns
        if allow_patterns:
            if not any(re.match(pattern, part) for pattern in allow_patterns):
                raise PathValidationError(f"Path component '{part}' doesn't match allowed patterns")
        # Otherwise use default safe pattern
        elif not SAFE_PATH_PATTERN.fullmatch(part):
            raise PathValidationError(f"Path component '{part}' contains invalid characters")

    # Verify path length
    if len(str(normalized)) > MAX_PATH_LENGTH:
        raise PathValidationError(f"Path exceeds maximum length of {MAX_PATH_LENGTH}")

    return normalized

def enforce_path_safety(path: Union[str, Path], root: Optional[Path] = None) -> Path:
    """Enforce path safety by sanitizing and validating."""
    path_obj = Path(path)
    if root is not None:
        base = Path(root).absolute()
        try:
            parts = path_obj.relative_to(base).parts if path_obj.anchor else path_obj.parts
        except ValueError as exc:
            raise PathValidationError("Path outside the allowed root") from exc
    else:
        base = Path(path_obj.anchor)
        parts = path_obj.parts[1:] if path_obj.anchor else path_obj.parts
    safe_path = base.joinpath(*(sanitize_path_component(part) for part in parts))
    return validate_safe_path(safe_path, root)

@lru_cache(maxsize=1)
def find_project_root() -> Path:
    """Find the project root directory."""
    current_dir = Path(os.path.abspath(__file__)).parent.parent.parent
    while current_dir != current_dir.parent:
        if any((current_dir / marker).exists() for marker in [".git", "pyproject.toml", "README.md"]):
            return current_dir
        current_dir = current_dir.parent
    raise RuntimeError("Unable to determine project root directory")

def project_path(*parts: Union[str, Path]) -> Path:
    """Create an absolute path relative to project root."""
    return PROJECT_ROOT.joinpath(*parts)
