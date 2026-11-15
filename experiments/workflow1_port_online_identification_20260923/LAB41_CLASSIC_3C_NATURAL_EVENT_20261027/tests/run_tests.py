"""Dependency-free test runner for environments without pytest."""

from __future__ import annotations

import inspect

import test_lab41


def main() -> None:
    tests = [(name, fn) for name, fn in inspect.getmembers(test_lab41, inspect.isfunction) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"PASS {name}")
    print(f"{len(tests)} passed")


if __name__ == "__main__":
    main()
