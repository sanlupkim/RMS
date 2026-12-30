""" Tests of the centroids of a detection from the FR file, of a fireball with a glow around it. """

from __future__ import print_function, division, absolute_import

from types import SimpleNamespace

import numpy as np

import RMS.ConfigReader as cr
import RMS.Detection as Detection
from RMS.Routines.Image import CoordinateFilter


NROWS, NCOLS = 240, 320
FRAMES = np.arange(50, 80)


def _position(i):
    return 60 + 6.*(i - 50), 40 + 3.*(i - 50)


def _blob(x, y, sigma, peak):
    ys, xs = np.mgrid[:NROWS, :NCOLS]
    return peak*np.exp(-((xs - x)**2 + (ys - y)**2)/(2.*sigma**2))


def _fireball(position, glow_side):
    """ FR file of a fireball with a glow glow_side px beside it, on one side and then on the other, its
        FF file (only the background), and the centroids found on the FF file. """

    frames = []
    for i in FRAMES:
        x, y = position(i)
        side = glow_side if (i//5)%2 else -glow_side
        frames.append(np.clip(20 + _blob(x, y, 3., 400) + _blob(x - side*0.45, y + side*0.9, 9., 110), 0,
            255).astype(np.uint8))

    n = len(FRAMES)
    fr = SimpleNamespace(lines=1, frameNum=[n], t=[list(FRAMES)], yc=[[NROWS//2]*n], xc=[[NCOLS//2]*n],
        size=[[NCOLS]*n], frames=[[np.pad(f, ((40, 40), (0, 0))) for f in frames]])

    background = np.full((NROWS, NCOLS), 20, np.uint8)
    ff = SimpleNamespace(nrows=NROWS, ncols=NCOLS, maxpixel=np.max(frames, axis=0), avepixel=background,
        stdpixel=np.full((NROWS, NCOLS), 2, np.uint8), nbits=8, fps=25.)

    centroids = np.array([[i, i, position(i)[0] + 2, max(position(i)[1], 6), 500, 20, 10, 0] for i in FRAMES],
        dtype=np.float64)

    return fr, SimpleNamespace(ff=ff, input_type='ff', fps=25.), centroids


def _config():
    config = cr.Config()
    config.width, config.height, config.gamma, config.deinterlace_order = NCOLS, NROWS, 1.0, -2

    return config


def test_glow_does_not_pull_the_centroid():
    """ The centroid follows the fireball and not the clouds it lights, the light is of both. """

    fr, img_handle, centroids = _fireball(_position, 12)
    result = Detection.frCentroids(centroids, fr, img_handle, _config())
    track = np.array([_position(i) for i in result[:, 1]])

    assert len(result) == len(FRAMES)
    assert np.max(np.hypot(*(result[:, 2:4] - track).T)) < 1.5

    # All the light, not only of the core
    core_light = _blob(100, 100, 3., 235).sum()
    assert np.min(result[:, 4]) > 1.5*core_light


def test_small_object_is_its_own_core():
    signal = np.zeros((20, 20))
    signal[5:10, 5:10] = np.arange(1, 26).reshape(5, 5)
    assert np.array_equal(Detection.brightCore(signal, 0.65, 49), signal > 0)

    # Fewer pixels above the threshold than the smallest core
    signal = np.arange(1, 401, dtype=np.float64).reshape(20, 20)**4
    assert np.count_nonzero(Detection.brightCore(signal, 0.9, 49)) == 49


def test_frames_of_the_glow_at_the_edge_are_removed():
    """ While the fireball is outside of the image only its glow is in it: these frames do not keep the
        centroid of the glow from the FF file. """

    position = lambda i: (60 + 6.*(i - 50), -14 + 5.*(i - 50))
    fr, img_handle, centroids = _fireball(position, 0)
    edge_filter = CoordinateFilter((NROWS, NCOLS), None, 5)

    # The glow is also in the FF file, before the FR file starts
    before = [[i, i, 40, 6, 500, 20, 10, 0] for i in (48, 49)]
    result = Detection.frCentroids(np.vstack((before, centroids)), fr, img_handle, _config(),
        edge_filter=edge_filter)

    assert result[0, 1] >= 52
    track = np.array([position(i) for i in result[:, 1]])
    assert np.max(np.hypot(*(result[:, 2:4] - track).T)) < 2
