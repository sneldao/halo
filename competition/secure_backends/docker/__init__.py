"""Local-process docker SDK emulation for running BaxBench inside one Modal sandbox."""

from docker import errors
from docker.docker_impl import Client

__all__ = ["Client", "errors", "from_env"]


def from_env():
    return Client()
