"""EARS-12: Playwright browser E2E tests for tools/dataset_splitter.html deterministic seed."""

from __future__ import annotations

from pathlib import Path
from playwright.sync_api import sync_playwright


SPLITTER_HTML = Path(__file__).resolve().parent.parent / "tools" / "dataset_splitter.html"


def test_splitter_deterministic_seed_ui_and_reproducibility_e2e() -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors: list[str] = []
        page.on("pageerror", lambda err: errors.append(str(err)))

        page.goto(SPLITTER_HTML.as_uri(), wait_until="domcontentloaded")
        assert page.locator("#enable-seed").is_visible()
        assert page.locator("#random-seed").input_value() == "42"

        # Toggle random off -> seed input must disable cleanly
        page.locator("#enable-random").uncheck()
        assert page.locator("#random-seed").is_disabled()
        page.locator("#enable-random").check()
        assert not page.locator("#random-seed").is_disabled()

        # Verify identical seed produces bit-identical paired & multi-class splits
        result = page.evaluate(
            """() => {
                const items = Array.from({length: 30}, (_, i) => `img_${String(i).padStart(3, '0')}.jpg`);
                const targets = {train: 21, valid: 6, test: 3};
                const run1 = window.__DPToolsSplitter.planDeterministicSplit(items, targets, {useRandom: true, useSeed: true, seed: 2026});
                const run2 = window.__DPToolsSplitter.planDeterministicSplit(items, targets, {useRandom: true, useSeed: true, seed: 2026});
                const runDiff = window.__DPToolsSplitter.planDeterministicSplit(items, targets, {useRandom: true, useSeed: true, seed: 99});
                const runSeq = window.__DPToolsSplitter.planDeterministicSplit(items, targets, {useRandom: false, useSeed: false});
                return { run1, run2, runDiff, runSeq };
            }"""
        )

        assert result["run1"] == result["run2"], "Same seed MUST yield identical splits"
        assert result["run1"]["train"] != result["runDiff"]["train"], "Different seeds should diverge"
        assert result["runSeq"]["train"][:3] == ["img_000.jpg", "img_001.jpg", "img_002.jpg"]
        assert not errors, f"Page errors in dataset_splitter.html: {errors}"
        browser.close()
