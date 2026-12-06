"""Tests for scripts/evaluate_cross_generator.py (issue #15).

    python -m unittest tests.test_evaluate_cross_generator -v

Uses tiny generated images and fake manifests, so the numbers here are only
checking the code, not model results.
"""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate_cross_generator as xg  # noqa: E402
import evaluate_in_distribution as ev  # noqa: E402

SPLIT_FIELDS = ["image_path", "label", "source_dataset", "generator", "split", "source_id", "md5"]


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def make_img(path, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), color).save(path)
    return path


class HoldoutSetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        mj = self.tmp / "genimage" / "midjourney"
        # 3 real + 3 fake Midjourney images, each a different color so MD5s differ
        self.imgs = {
            "r_ok": make_img(mj / "real" / "ILSVRC_ok1.JPEG", (10, 0, 0)),
            "r_ok2": make_img(mj / "real" / "ILSVRC_ok2.JPEG", (20, 0, 0)),
            "r_shared_src": make_img(mj / "real" / "ILSVRC_shared.JPEG", (30, 0, 0)),
            "f_ok": make_img(mj / "fake" / "mj_ok1.png", (0, 10, 0)),
            "f_ok2": make_img(mj / "fake" / "mj_ok2.png", (0, 20, 0)),
            "f_dup": make_img(mj / "fake" / "mj_dup.png", (0, 30, 0)),
        }
        # a training image that is byte-identical to f_dup
        train_dup = make_img(self.tmp / "cifake" / "train" / "FAKE" / "x.png", (0, 30, 0))
        label = {"r": 0, "f": 1}
        index_rows = [{"path": str(p), "label": label[k[0]], "generator": "midjourney",
                       "source_name": p.name} for k, p in self.imgs.items()]
        index_rows.append({"path": str(self.tmp / "genimage" / "sd14" / "fake" / "s.png"),
                           "label": 1, "generator": "sd14", "source_name": "s.png"})
        self.index = self.tmp / "genimage" / "index.csv"
        write_csv(self.index, ["path", "label", "generator", "source_name"], index_rows)

        self.splits = self.tmp / "splits"
        train = [
            {"image_path": str(train_dup), "label": 1, "source_dataset": "cifake", "generator": "cifake",
             "split": "train", "source_id": "x", "md5": ev.file_md5(train_dup)},
            # an SD 1.4 real that reuses the same ImageNet photo as r_shared_src
            {"image_path": str(self.tmp / "genimage" / "sd14" / "real" / "ILSVRC_shared.JPEG"), "label": 0,
             "source_dataset": "genimage", "generator": "sd14", "split": "train",
             "source_id": "ILSVRC_shared.JPEG", "md5": "0" * 32},
        ]
        write_csv(self.splits / "train.csv", SPLIT_FIELDS, train)
        for s in ("val", "test"):
            write_csv(self.splits / f"{s}.csv", SPLIT_FIELDS, [])
        holdout = [{"image_path": str(self.imgs[k]), "label": label[k[0]], "source_dataset": "genimage",
                    "generator": "midjourney", "split": "cross_generator_test",
                    "source_id": self.imgs[k].name, "md5": ev.file_md5(self.imgs[k])}
                   for k in ("r_ok", "f_ok")]
        write_csv(self.splits / "cross_generator_test.csv", SPLIT_FIELDS, holdout)

    def test_full_holdout_drops_leaks(self):
        rows = xg.load_full_holdout(self.splits, self.index)
        names = {Path(r["path"]).name for r in rows}
        self.assertEqual(names, {"ILSVRC_ok1.JPEG", "ILSVRC_ok2.JPEG", "mj_ok1.png", "mj_ok2.png"})
        self.assertNotIn("mj_dup.png", names)          # identical file in train
        self.assertNotIn("ILSVRC_shared.JPEG", names)  # same ImageNet photo as a train image
        self.assertTrue(all(r["generator"] == "midjourney" for r in rows))

    def test_full_holdout_is_superset_of_official(self):
        args = xg.parse_args(["--splits-dir", str(self.splits), "--genimage-index", str(self.index)])
        sets = xg.build_sets(args)
        official = {ev.rel(r["path"]) for r in sets["holdout"][0]}
        full = {ev.rel(r["path"]) for r in sets["holdout_full"][0]}
        self.assertTrue(official <= full)
        self.assertIsNone(sets["holdout"][1])
        self.assertIsInstance(sets["holdout_jpeg"][1], xg.rb.JPEGCompress)
        self.assertEqual(sets["holdout_jpeg"][1].quality, 95)
        # the jpeg set is the same images as the official holdout, only re-encoded
        self.assertEqual(sets["holdout_jpeg"][0], sets["holdout"][0])

    def test_rejects_other_generators_and_single_class(self):
        with self.assertRaises(ValueError):
            xg.check_holdout_rows([{"path": str(self.imgs["r_ok"]), "label": 0, "generator": "sd14"},
                                   {"path": str(self.imgs["f_ok"]), "label": 1, "generator": "midjourney"}], "x")
        with self.assertRaises(ValueError):
            xg.check_holdout_rows([{"path": str(self.imgs["r_ok"]), "label": 0, "generator": "midjourney"}], "x")

    def test_missing_images_reported(self):
        with self.assertRaises(FileNotFoundError):
            xg.check_holdout_rows([{"path": str(self.tmp / "nope.png"), "label": 0, "generator": "midjourney"},
                                   {"path": str(self.imgs["f_ok"]), "label": 1, "generator": "midjourney"}], "x")


class InDistReferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.splits, self.results = self.tmp / "splits", self.tmp / "results"
        # 4 CIFAKE + 2 GenImage test images
        test = []
        for i, (src, lab) in enumerate([("cifake", 0), ("cifake", 1), ("cifake", 0), ("cifake", 1),
                                        ("genimage", 0), ("genimage", 1)]):
            test.append({"image_path": str(self.tmp / f"img{i}.png"), "label": lab, "source_dataset": src,
                         "generator": src, "split": "test", "source_id": f"img{i}", "md5": "0" * 32})
        write_csv(self.splits / "test.csv", SPLIT_FIELDS, test)
        # model gets every CIFAKE image right and one of two GenImage images wrong
        preds = [{"image_path": ev.rel(r["image_path"]), "model": "clip_linear", "label": r["label"],
                  "pred_label": r["label"] if i != 5 else 0, "p_fake": "0.5"} for i, r in enumerate(test)]
        write_csv(self.results / "in_distribution_predictions.csv", ev.PRED_FIELDS, preds)
        summ = dict.fromkeys(ev.SUMMARY_FIELDS, "")
        summ.update(model="clip_linear", status="evaluated", test_images=6, accuracy=round(5 / 6, 6), roc_auc=0.9)
        write_csv(self.results / "in_distribution_evaluation.csv", ev.SUMMARY_FIELDS, [summ])

    def test_reference_numbers(self):
        ref = xg.in_dist_reference("clip_linear", self.results, self.splits)
        self.assertAlmostEqual(ref["accuracy"], 5 / 6)
        self.assertAlmostEqual(ref["genimage_accuracy"], 0.5)
        self.assertEqual(ref["genimage_images"], 2)
        self.assertEqual(ref["roc_auc"], 0.9)

    def test_unevaluated_model_has_no_reference(self):
        self.assertIsNone(xg.in_dist_reference("resnet50", self.results, self.splits))

    def test_reference_from_another_checkpoint_is_refused(self):
        self.assertIsNone(xg.in_dist_reference(
            "clip_linear", self.results, self.splits,
            expected_checkpoint_md5="different-checkpoint"))

    def test_summary_mismatch_is_caught(self):
        summ = dict.fromkeys(ev.SUMMARY_FIELDS, "")
        summ.update(model="clip_linear", status="evaluated", test_images=6, accuracy=0.99, roc_auc=0.9)
        write_csv(self.results / "in_distribution_evaluation.csv", ev.SUMMARY_FIELDS, [summ])
        with self.assertRaises(ValueError):
            xg.in_dist_reference("clip_linear", self.results, self.splits)


class ResultsTest(unittest.TestCase):
    def test_upsert_replaces_and_orders(self):
        def row(m, s, acc):
            r = dict.fromkeys(xg.FIELDS, "")
            r.update(model=m, eval_set=s, accuracy=acc)
            return r
        rows = [row("clip_linear", "holdout_jpeg", "0.1"), row("resnet50", "holdout", "0.2")]
        rows = xg.upsert(rows, row("clip_linear", "holdout", "0.3"))
        rows = xg.upsert(rows, row("resnet50", "holdout", "0.4"))
        self.assertEqual([(r["model"], r["eval_set"], r["accuracy"]) for r in rows],
                         [("resnet50", "holdout", "0.4"), ("clip_linear", "holdout", "0.3"),
                          ("clip_linear", "holdout_jpeg", "0.1")])


if __name__ == "__main__":
    unittest.main()
