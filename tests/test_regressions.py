"""Regression tests (no model server, no network): python -m unittest discover tests"""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pymupdf

from robodaily import figure, pipeline, similar, stats, tldr, weekly


class PublishTest(unittest.TestCase):
    def run_with(self, rss_items):
        hf = [{"paper": {"id": f"2612.{n:05d}", "title": "LLM", "summary": "text", "upvotes": 9}} for n in range(30)]
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.multiple(pipeline, DATA=Path(d), llm_base=lambda u=None: "url", _hf=lambda day: hf,
                                    _rss=lambda cat: ("2026-12-25", rss_items)), \
                mock.patch.object(pipeline.time, "sleep"), \
                mock.patch.object(pipeline, "process", return_value=True) as process, \
                mock.patch.object(weekly, "maybe_run") as maybe_run:
            pipeline.run()
        return process, maybe_run

    def test_no_issue_from_hf_papers_alone(self):
        process, maybe_run = self.run_with([])
        process.assert_not_called()
        maybe_run.assert_called_once()

    def test_normal_day_is_published(self):
        process, _ = self.run_with([dict(id="2612.90001", kind="new", title="robot", abstract="", authors=[], cats=["cs.RO"])])
        process.assert_called_once()


class RelatedTest(unittest.TestCase):
    def test_weekly_card_does_not_list_itself(self):
        recs = {i: {"id": i, "day": d, "rank": 1, "title": i}
                for i, d in (("A", "2026-12-14"), ("B", "2026-12-15"), ("C", "2026-12-16"))}
        vecs = {"A": np.array([1, 0]), "B": np.array([.9, .436]), "C": np.array([.8, .6])}
        with mock.patch.multiple(similar, corpus=lambda: recs, vectors=lambda r: vecs):
            self.assertEqual([x["title"] for x in similar.related(["A"], "")["A"]], ["B", "C"])


class NumberTest(unittest.TestCase):
    def test_nums(self):
        self.assertEqual(tldr.nums("54,000 demos"), {"54000"})
        self.assertEqual(tldr.nums("in 2025 100 tasks"), {"2025", "100"})
        self.assertEqual(tldr.nums("tasks 3,4"), {"3", "4"})

    def test_supported(self):
        for sentence, source in (("580,000 frames", "580, 000 frames"), ("54000 demos", "54 000 demos"),
                                 ("100 tasks", "in 2025 100 tasks"), ("5.4 万条演示", "54,000 demos"),
                                 ("120 万帧", "1.2 million frames"), ("3 个任务", "three tasks"), ("20 个任务", "twenty tasks"),
                                 ("1,234.5 hours", "1, 234.5 hours"), ("54k demos", "54,000 demos"), ("5 千克", "5 kg"),
                                 ("10 千牛", "10 kN"), ("4 万向轮", "4 casters")):
            self.assertEqual(tldr.unsupported(sentence, source), set(), sentence)

    def test_unsupported(self):
        self.assertEqual(tldr.unsupported("提升 99.9 个点", "gains 31.7 points"), {"99.9"})
        self.assertEqual(tldr.unsupported("5.5 万条", "54,000 demos"), {"5.5 万"})
        self.assertEqual(tldr.unsupported("12 千牛", "10 kN"), {"12 千"})
        self.assertEqual(tldr.unsupported("55k demos", "54,000 demos"), {"55"})

    def test_wrong_number_in_chinese_is_rewritten(self):
        good = dict.fromkeys(tldr.FIELDS, "31.7")
        chat = mock.Mock(side_effect=[{**good, "result_zh": "提升 99.9 个点"}, good])
        with mock.patch.object(tldr, "chat", chat):
            self.assertEqual(tldr.summarize("t", "", "gains 31.7 points", "url"), good)
        self.assertIn("99.9", chat.call_args.args[1])


class FigureTest(unittest.TestCase):
    def test_footnote_and_blank_space_above_figure_are_cropped(self):
        """The embedded figure's invisible box reaches into the author block."""
        with tempfile.TemporaryDirectory() as d:
            art = pymupdf.open()
            p = art.new_page(width=460, height=300)
            p.draw_rect((10, 150, 450, 290), color=(0, 0, 1), fill=(.8, .9, 1))
            png = p.get_pixmap(alpha=True).tobytes("png")
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_image((70, 150, 530, 450), stream=png)
            page.insert_text((250, 180), "*Equal contribution", fontsize=8)
            page.insert_text((70, 465), "Figure 1. Overview of the method.", fontsize=10)
            for k in range(12):
                page.insert_text((70, 520 + 12 * k), "body text of the paper " * 4, fontsize=10)
            f = str(Path(d) / "p.pdf")
            doc.save(f)
            _, info = figure.extract_one(f)
        self.assertEqual(info["status"], "ok")
        self.assertGreater(info["bbox"][1], 290)
        self.assertLess(info["bbox"][1], 301)
        self.assertGreater(info["bbox"][3], 439)

    def test_narrow_bar_next_to_caption_links_figure(self):
        """2612.39768: the only element near the caption is a 3.5 pt bar; the wide bar above it is > GAP away."""
        with tempfile.TemporaryDirectory() as d:
            art = pymupdf.open()
            p = art.new_page(width=460, height=150)
            p.draw_rect((0, 0, 460, 150), color=None, fill=(.6, .8, 1))
            png = p.get_pixmap().tobytes("png")
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_image((70, 150, 530, 300), stream=png)
            page.draw_rect((200, 308, 450, 319), color=None, fill=(.7, .7, .7))
            page.draw_rect((200, 328, 203.5, 339), color=None, fill=(0, .5, .5))
            page.insert_text((70, 365), "Fig. 1. Overview of the method.", fontsize=10)
            f = str(Path(d) / "p.pdf")
            doc.save(f)
            _, info = figure.extract_one(f)
        self.assertEqual(info["status"], "ok")
        self.assertLess(info["bbox"][1], 155)
        self.assertGreater(info["bbox"][3], 338)


class PageTest(unittest.TestCase):
    def test_counted_pages(self):
        for p in ("/", "/about.html", "/search.html", "/2026-11-23/", "/weekly/2026-W50/", "/weekly/2026-W50/index.html"):
            self.assertTrue(stats.PAGE_RE.match(p), p)
        for p in ("/search.json", "/weekly/", "/2026-11-23/img/2611.26745.jpg", "/admin/"):
            self.assertFalse(stats.PAGE_RE.match(p), p)

    def test_all_affiliations_are_shown(self):
        affs = [f"Institute {n}" for n in range(1, 8)]
        score = {"score": 3}
        row = {"c": dict(id="2611.00001", title="T", authors=["A"], src=["arxiv"]),
               "t": {"tags": [], "relevance": "core"},
               "d": dict(affiliations=affs, why_zh="", why_en="", tldr=dict.fromkeys(tldr.FIELDS, ""), real_robot=True,
                         code="none", novelty=score, significance=score, evidence_strength=score)}
        row["s"] = pipeline.final_score(row["c"], row["t"], row["d"])
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.multiple(pipeline, SITE=Path(d), _stars=lambda: None, _img=lambda *a: None), \
                mock.patch.object(similar, "related", return_value={}), mock.patch.object(similar, "write_search"):
            pipeline.render("2026-11-23", [row], [], {"n_all": 1, "n_rel": 1, "n_deep": 1, "topics": []})
            page = (Path(d) / "2026-11-23" / "index.html").read_text()
            json.loads((Path(d) / "archive.json").read_text())
        for a in affs:
            self.assertIn(a, page)


class ThemeTest(unittest.TestCase):
    def test_templates_get_dark_mode(self):
        parts = {**pipeline.THEME_PARTS, "{{STAR}}": "", "{{STAR_CSS}}": "", "{{STAR_JS}}": ""}
        for name in ("daily.html", "search.html", "about.html"):
            page = pipeline._fill((pipeline.ROOT / "robodaily" / "templates" / name).read_text(), parts)
            self.assertNotIn("{{THEME", page, name)
            self.assertIn('id="theme"', page, name)
            self.assertIn(":root[data-theme=dark]", page, name)
            self.assertLess(page.index("rd_theme"), page.index("<body"), name)   # theme is set before the page paints


if __name__ == "__main__":
    unittest.main()
