import unittest
from unittest import mock

from tpu_top import versions
from tpu_top.theme import build_palette
from tpu_top.widgets import header_texts

STACK = [("jax", "0.12.1"), ("libtpu", "0.0.54"), ("tpu-info", "0.14.2")]


def header(width, versions=STACK, **kwargs):
    args = dict(
        topology="TPU v7x-8",
        summary="4 chips · 8 cores",
        host="t1v-n-6c1e2a4b-w-0",
        versions=versions,
        state="live",
        mock=False,
        interval=0.5,
        app_version="0.1.9",
    )
    args.update(kwargs)
    return header_texts(build_palette(), width, **args)


class TestHeader(unittest.TestCase):

    def test_versions_next_to_host(self):
        left, right = header(200)
        self.assertIn("t1v-n-6c1e2a4b-w-0  │  jax 0.12.1  libtpu 0.0.54  tpu-info 0.14.2", left.plain)
        self.assertIn("4 chips · 8 cores", left.plain)
        self.assertEqual(right.plain, "tpu-top 0.1.9  ● live 0.5s")

    def test_missing_package_shows_a_dash(self):
        left, _ = header(200, versions=[("jax", None), ("libtpu", "0.0.54"), ("tpu-info", None)])
        self.assertIn("jax —  libtpu 0.0.54  tpu-info —", left.plain)

    def test_narrow_bar_drops_whole_parts(self):
        for width in range(40, 220):
            left, right = header(width, mock=True)
            text = left.plain + right.plain
            if left.cell_len + right.cell_len + 1 > width:
                # Only the parts that are always shown may overflow.
                self.assertNotIn("│", text, width)
            # Versions are dropped from the end, never cut in the middle.
            for name, version in STACK:
                if name in text:
                    self.assertIn(f"{name} {version}", text, width)
            self.assertIn("MOCK DATA", right.plain, width)
            self.assertIn("● live", right.plain, width)

    def test_drop_order(self):
        # The narrowest bar that still shows everything.
        full = next(w for w in range(40, 400) if "tpu-top 0.1.9" in header(w)[1].plain)
        # Just too narrow for everything: the tpu-top version goes first.
        left, right = header(full - 1)
        self.assertNotIn("tpu-top 0.1.9", right.plain)
        self.assertIn("4 chips", left.plain)
        self.assertIn("tpu-info 0.14.2", left.plain)
        # Then the chip summary, before any software version.
        left, _ = header(full - 16)
        self.assertNotIn("4 chips", left.plain)
        self.assertIn("tpu-info 0.14.2", left.plain)
        # The host name outlives the versions.
        left, _ = header(60)
        self.assertIn("t1v-n-6c1e2a4b-w-0", left.plain)
        self.assertNotIn("jax", left.plain)


class TestVersions(unittest.TestCase):

    def test_package_version(self):
        self.assertIsNone(versions.package_version("surely-not-an-installed-package"))
        self.assertTrue(versions.package_version("surely-not-an-installed-package", "textual"))

    def test_stack_versions(self):
        found = {"jax": "0.12.1", "libtpu-nightly": "0.0.54.dev20261201"}

        def fake_version(name):
            if name in found:
                return found[name]
            raise versions.importlib.metadata.PackageNotFoundError(name)

        with mock.patch.object(versions.importlib.metadata, "version", side_effect=fake_version), \
                mock.patch.object(versions, "_module_version", return_value=None):
            self.assertEqual(
                versions.stack_versions(),
                [("jax", "0.12.1"), ("libtpu", "0.0.54.dev20261201"), ("tpu-info", None)],
            )


if __name__ == "__main__":
    unittest.main()
