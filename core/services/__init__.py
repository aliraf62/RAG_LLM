"""
Service layer components.

This package contains service classes that implement business logic and
coordinate interactions between different system components.
"""

from importlib import import_module

from core.services.customer_service import customer_service

# Authentication only needs customer settings, not the indexing and export stacks.
_SERVICES = {
    "build_index": "indexing_service",
    "get_vector_store_path": "indexing_service",
    "export_guides": "export_service",
    "get_instance": "component_service",
    "copy_asset": "asset_manager",
}


def __getattr__(name):
    if name not in _SERVICES:
        raise AttributeError(name)
    return getattr(import_module(f".{_SERVICES[name]}", __name__), name)


__all__ = ["customer_service", *_SERVICES]
