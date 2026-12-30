import numpy as np
import pytest

from robots_gym import network


def test_a_file_is_read_with_and_without_a_header():
    layers = [(np.arange(6, dtype="<f4").reshape(2, 3), np.array([0.5, -0.5], dtype="<f4"))]
    for header in (True, False):
        data = network.save(layers, header=header)
        assert data.startswith(network.MAGIC) == header
        ((weights, biases),) = network.load(data)
        np.testing.assert_array_equal(weights, layers[0][0])
        np.testing.assert_array_equal(biases, layers[0][1])
    with pytest.raises(ValueError, match="too many"):
        network.load(network.save(layers) + b"\0")
    newer = bytearray(network.save(layers))
    newer[4] = 2
    with pytest.raises(ValueError, match="version 2"):
        network.load(bytes(newer))
