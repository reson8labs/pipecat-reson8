from importlib.metadata import version

import pipecat_reson8


def test_version_matches_distribution_metadata():
    assert pipecat_reson8.__version__ == version("pipecat-reson8")
