"""Small docker.errors subset for the local BaxBench execution seam."""


class DockerException(Exception):
    pass


class APIError(DockerException):
    pass


class NotFound(APIError):
    pass


class BuildError(DockerException):
    pass
