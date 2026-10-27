"""Reading a COPC file that was cut short.

The root hierarchy page sits at the end of a COPC file. Upstream laspy parsed whatever a
short read returned, so a truncated file lost its hierarchy and read as 0 points, or as
the few nodes a partial page still listed, without any error. This fork raises instead.
"""

import io
from pathlib import Path

import pytest

import laspy
from laspy import CopcReader
from laspy.errors import TruncatedPointDataError

DATA = Path(__file__).parent / "data"
SIMPLE = DATA / "simple.copc.laz"
WITH_PAGE = DATA / "simple_with_page.copc.laz"

pytestmark = pytest.mark.skipif("not laspy.LazBackend.Lazrs.is_available()")


class _ReadOnly:
    """A stream without ``readinto``, so the reader takes its plain ``read`` path."""

    def __init__(self, data):
        self._f = io.BytesIO(data)

    def read(self, n=-1):
        return self._f.read(n)

    def seek(self, pos, whence=io.SEEK_SET):
        return self._f.seek(pos, whence)

    def tell(self):
        return self._f.tell()

    def close(self):
        self._f.close()


def _root_page_offset(path):
    with CopcReader.open(path) as reader:
        return reader.copc_info.hierarchy_root_offset


def test_intact_file_reads_every_point():
    with CopcReader.open(SIMPLE) as reader:
        assert len(reader.query()) == reader.header.point_count


@pytest.mark.parametrize(
    "cut",
    [
        pytest.param(lambda size, root: size // 2, id="half"),
        pytest.param(lambda size, root: root, id="whole-root-page"),
        pytest.param(lambda size, root: root + 100, id="inside-root-page"),
        pytest.param(lambda size, root: size - 1, id="last-byte"),
    ],
)
def test_open_raises_on_a_cut_root_page(cut):
    data = SIMPLE.read_bytes()
    keep = cut(len(data), _root_page_offset(SIMPLE))
    with pytest.raises(TruncatedPointDataError, match="root hierarchy page"):
        CopcReader.open(io.BytesIO(data[:keep]))


def test_open_raises_on_a_cut_file_given_by_path(tmp_path):
    path = tmp_path / "cut.copc.laz"
    path.write_bytes(SIMPLE.read_bytes()[:-1])
    with pytest.raises(TruncatedPointDataError):
        CopcReader.open(path)


def test_query_raises_on_a_cut_child_hierarchy_page():
    # the child page follows the root page, so this cut keeps the root page whole
    data = WITH_PAGE.read_bytes()
    with CopcReader.open(io.BytesIO(data[:-20])) as reader:
        with pytest.raises(TruncatedPointDataError, match="hierarchy page"):
            reader.query()


@pytest.mark.parametrize("wrap", [io.BytesIO, _ReadOnly], ids=["readinto", "read"])
def test_query_raises_when_point_chunks_run_past_the_end(wrap):
    data = SIMPLE.read_bytes()
    with CopcReader(wrap(data)) as reader:
        entry = max(reader.root_page.entries.values(), key=lambda e: e.offset)
        entry.offset = len(data) - 10
        with pytest.raises(TruncatedPointDataError, match="point chunks"):
            reader.query()


class _Trickle(io.RawIOBase):
    """A raw stream whose ``readinto`` hands over at most 100 bytes per call."""

    def __init__(self, data):
        self._f = io.BytesIO(data)

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, pos, whence=io.SEEK_SET):
        return self._f.seek(pos, whence)

    def tell(self):
        return self._f.tell()

    def read(self, n=-1):
        return self._f.read(n)

    def readinto(self, buf):
        chunk = self._f.read(min(len(buf), 100))
        buf[: len(chunk)] = chunk
        return len(chunk)


def test_a_stream_that_fills_the_buffer_in_parts_reads_every_point():
    with CopcReader(_Trickle(SIMPLE.read_bytes())) as reader:
        assert len(reader.query()) == reader.header.point_count


class _FakeHttp:
    """Stands in for HttpRangeStream; every instance serves ``data``."""

    data = b""

    def __init__(self, url):
        self.url = url
        self.pos = 0

    def seek(self, pos, whence=io.SEEK_SET):
        self.pos = pos

    def read(self, n):
        out = self.data[self.pos : self.pos + n]
        self.pos += len(out)
        return out

    def tell(self):
        return self.pos

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@pytest.mark.parametrize("strategy", ["queue", "thread"])
def test_http_query_raises_when_point_chunks_run_past_the_end(monkeypatch, strategy):
    import laspy.copc

    data = SIMPLE.read_bytes()
    monkeypatch.setattr(laspy.copc, "HttpRangeStream", _FakeHttp)
    monkeypatch.setattr(_FakeHttp, "data", data)
    with CopcReader(_FakeHttp("http://x"), _http_strategy=strategy) as reader:
        assert len(reader.query()) == reader.header.point_count
        entry = max(reader.root_page.entries.values(), key=lambda e: e.offset)
        entry.offset = len(data) - 10
        with pytest.raises(TruncatedPointDataError, match="point chunks"):
            reader.query()
