import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from prepare import promote, seed_tree


class KernelStorageTests(TestCase):
    def test_triton_groups_survive_removing_the_original_artifacts(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "persistent"
            with TemporaryDirectory() as cache:
                source = Path(cache) / "hash"
                source.mkdir()
                image = source / "x.cubin"
                image.write_bytes(b"gpu")
                group = source / "__grp__x.json"
                group.write_text(json.dumps({"child_paths": {"x.cubin": str(image)}}))
                seed_tree(Path(cache), dest)
            data = json.loads((dest / "hash" / group.name).read_text())
            self.assertEqual(Path(data["child_paths"]["x.cubin"]).read_bytes(), b"gpu")

    def test_promote_preserves_existing_builds_and_ignores_unrelated_files(self):
        with TemporaryDirectory() as tmp:
            work, dest = Path(tmp) / "build", Path(tmp) / "libraries"
            source = work / "sampling" / "sampling.so"
            source.parent.mkdir(parents=True)
            source.write_bytes(b"first")
            source.with_name("stale.so").write_bytes(b"unused")
            promote(work, dest)
            source.write_bytes(b"second")
            promote(work, dest)
            self.assertEqual((dest / "sampling" / "sampling.so").read_bytes(), b"first")
            self.assertFalse((dest / "sampling" / "stale.so").exists())
