"""Container and ExecResult types exposed by the local docker SDK emulation."""

from docker.docker_impl import Container, ExecResult

__all__ = ["Container", "ExecResult"]
