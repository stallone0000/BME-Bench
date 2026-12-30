#!/usr/bin/env python3
"""Wave-2 Cached Unpaywall Booster for BME-Bench (Subagent 3).

Zero Europe PMC re-sweep: reads cached unresolved Strategy A Europe PMC ("github.com" /
"gitlab.com") DOIs from /data/shared/benchmarks/bme-bench/logs/worker_biorxiv_meta_cache.json,
filters to:
  (1) The 3 under-50 IEEE EMBC themes: T06_CPS, T10_TDST, T08_BSWS
  (2) All Tier1-CNS flagship journals (Nature, Science, Cell, Nat Biomed Eng, Nat Methods,
      Nat Biotechnol, Nat Mach Intell, Nat Comput Sci, Nat Photonics, Nat Med, Sci Robot,
      Sci Transl Med)

Resolves downloadable 200-OK %PDF- via:
  - 12-thread Unpaywall API (url_for_pdf + url_for_landing_page arXiv/bioRxiv/medRxiv conversion)
  - Direct IOPscience OA PDF (10.1088/.../pdf)
  - bioRxiv/medRxiv /details/ latest-version early CDN path conversion when 10.1101/... is found
  - On-demand Europe PMC fullTextXML GitHub/GitLab hint extraction

Registers verified 2025-2026 seeds atomically via core.verify_and_store_seed(..., "epmc_cached_wave2", ...).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, "/data/shared/benchmarks/bme-bench/scripts")
import bme_harvest_core as core  # noqa: E402
import worker_biorxiv_medrxiv_pubs as w1  # noqa: E402

META_CACHE_PATH = core.LOGS_DIR / "worker_biorxiv_meta_cache.json"
LOG_PATH = core.LOGS_DIR / "worker_biorxiv_wave2.log"
SUMMARY_PATH = core.LOGS_DIR / "worker_biorxiv_wave2_summary.json"

OA_UA = core.OA_HEADERS["User-Agent"]

TIER1_CNS_FLAGSHIP = {
    "Nature",
    "Science",
    "Cell",
    "Nature Biomedical Engineering",
    "Nature Methods",
    "Nature Biotechnology",
    "Nature Machine Intelligence",
    "Nature Computational Science",
    "Nature Photonics",
    "Nature Medicine",
    "Science Robotics",
    "Science Translational Medicine",
}

# Broad targeted matchers for the 3 under-50 IEEE EMBC themes
T06_CPS_RE = re.compile(
    r"\b(cardiac|cardiovascular|heart|aortic|aorta|coronary|hemodynamic|haemodynamic|blood\s+flow|"
    r"ffr\b|fractional\s+flow|pulmonary|lung|respirat|ventilat|arrhythmi|atrial|ventricul|myocardi|"
    r"echocardiogra|ecg\b|ekg\b|valve|mitral|vascular|arterial|vessel|perfusion|spirometr|"
    r"hypertension|heart\s+failure|stroke|thromb|aneurysm|stenosis|cardiopulmonary|physiolog)\b",
    re.I,
)
T10_TDST_RE = re.compile(
    r"\b(radiotherap|radiation\s+therapy|imrt\b|vmat\b|proton\s+therapy|brachytherap|dosimetr|"
    r"dose\s+(?:calc|pred|dist|opt|plan|map)|treatment\s+plan|insulin|glucose|glycem|"
    r"artificial\s+pancreas|anesthesia|anaesthesia|hifu\b|focused\s+ultrasound|ablation|"
    r"photodynamic|photothermal|microfluidic|biosensor|point[- ]of[- ]care|"
    r"diagnostic\s+(?:assay|device|test|platform|system)|therapeutic|drug\s+delivery|"
    r"nanoparticle|closed[- ]loop|surgical\s+guid|catheter|stent|endoscop|laparoscop|"
    r"organ[- ]on[- ]a[- ]chip|lab[- ]on[- ]a[- ]chip|pcr\b|crispr\s+diag)\b",
    re.I,
)
T08_BSWS_RE = re.compile(
    r"\b(wearable|ppg\b|rppg|photoplethysmogra|smartwatch|smart\s+ring|wristband|cuffless|"
    r"blood\s+pressure|semg\b|emg\b|electromyogra|sleep\b|polysomnogra|vital\s+sign|spo2|heart\s+rate|"
    r"inertial\s+measurement|\bimu\b|acceleromet|gyroscope|ubiquitous|ambulatory|human[- ]machine|"
    r"tactile\s+sensor|flexible\s+sensor|epidermal|e[- ]skin|skin[- ]interfaced|patch\s+sensor|"
    r"mobile\s+health|mhealth|smartphone\s+sensor)\b",
    re.I,
)

_log_lock = threading.Lock()


def log(msg: str) -> None:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with _log_lock:
        print(line, flush=True)
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a") as f:
                f.write(line + "\n")
        except Exception:
            pass


def classify_wave2_target(c: dict[str, Any]) -> tuple[list[str], str]:
    """Return (matched_tags, preferred_hint_theme). Priority for hint_theme: T08 -> T06 -> T10 -> existing."""
    blob = f"{c.get('title') or ''} {c.get('abstract') or ''}"
    tags: list[str] = []
    if T08_BSWS_RE.search(blob):
        tags.append("T08_BSWS")
    if T06_CPS_RE.search(blob):
        tags.append("T06_CPS")
    if T10_TDST_RE.search(blob):
        tags.append("T10_TDST")
    if c.get("venue") in TIER1_CNS_FLAGSHIP:
        tags.append("Tier1-CNS")

    # Prefer the rarest under-50 theme tag if matched
    if "T08_BSWS" in tags:
        hint = "T08_BSWS"
    elif "T06_CPS" in tags:
        hint = "T06_CPS"
    elif "T10_TDST" in tags:
        hint = "T10_TDST"
    else:
        hint = c.get("hint_theme") or w1.infer_hint_theme(c.get("venue", ""), c.get("title", ""), c.get("abstract", ""))
    return tags, hint


def extract_unpaywall_pdfs(upw_dict: dict[str, Any]) -> list[str]:
    """Extract all usable direct PDF URLs from an Unpaywall record, including:
    - direct non-blocked url_for_pdf
    - arXiv abs/pdf URLs from url_for_landing_page
    - bioRxiv/medRxiv 10.1101/... converted via /details/ to direct early CDN PDF!
    """
    pdfs: list[str] = []
    preprint_dois_to_resolve: list[tuple[str, str]] = []

    for loc in upw_dict.get("oa_locations") or []:
        pu = str(loc.get("url_for_pdf") or "").strip()
        lu = str(loc.get("url_for_landing_page") or loc.get("url") or "").strip()

        # Check direct PDF URL
        if pu:
            low = pu.lower()
            if "biorxiv.org/content/10.1101/" in low:
                m = re.search(r"(10\.1101/[0-9.]+)", pu)
                if m:
                    preprint_dois_to_resolve.append(("biorxiv", m.group(1)))
            elif "medrxiv.org/content/10.1101/" in low:
                m = re.search(r"(10\.1101/[0-9.]+)", pu)
                if m:
                    preprint_dois_to_resolve.append(("medrxiv", m.group(1)))
            elif not w1.is_blocked_pdf_url(pu):
                npu = core.normalize_pdf_url(pu)
                if npu and npu not in pdfs:
                    pdfs.append(npu)

        # Check landing page for arXiv or bioRxiv/medRxiv DOI if no PDF from this loc
        if lu:
            m_ax = re.search(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?)", lu, re.I)
            if m_ax:
                ax_pdf = f"https://arxiv.org/pdf/{m_ax.group(1)}.pdf"
                if ax_pdf not in pdfs:
                    pdfs.append(ax_pdf)
            elif "biorxiv.org" in lu.lower():
                m = re.search(r"(10\.1101/[0-9.]+)", lu)
                if m:
                    preprint_dois_to_resolve.append(("biorxiv", m.group(1)))
            elif "medrxiv.org" in lu.lower():
                m = re.search(r"(10\.1101/[0-9.]+)", lu)
                if m:
                    preprint_dois_to_resolve.append(("medrxiv", m.group(1)))

    # Resolve any non-early 10.1101 preprint DOIs to direct early CDN PDFs
    if not pdfs and preprint_dois_to_resolve:
        seen_p: set[tuple[str, str]] = set()
        for srv, pdoi in preprint_dois_to_resolve:
            if (srv, pdoi) in seen_p:
                continue
            seen_p.add((srv, pdoi))
            ep = w1.resolve_latest_biorxiv_early_pdf(srv, pdoi)
            if ep and ep not in pdfs:
                pdfs.append(ep)

    return sorted(dict.fromkeys(pdfs), key=w1.pdf_url_priority)


def resolve_wave2_via_unpaywall(targets: list[dict[str, Any]], max_workers: int = 12) -> list[dict[str, Any]]:
    t0 = time.time()
    log(f"[Wave2 Resolver] Querying Unpaywall (12 threads) + IOPscience for {len(targets)} cached unresolved EPMC DOIs...")
    resolved: list[dict[str, Any]] = []
    done_cnt = 0
    consec_429 = 0
    aborted = False
    lock = threading.Lock()

    def _one(c: dict[str, Any]) -> None:
        nonlocal done_cnt, consec_429, aborted
        with lock:
            if aborted:
                return
        doi = (c.get("doi") or "").strip().lower()
        pdfs: list[str] = []
        if doi.startswith("10.1088/"):
            pdfs.append(f"https://iopscience.iop.org/article/{doi}/pdf")

        u = f"https://api.unpaywall.org/v2/{urllib.parse.quote(doi, safe='')}?email=bmebench@example.org"
        code, data = w1.http_get_bytes(u, headers={"User-Agent": OA_UA}, timeout=12, max_bytes=512_000, retries=2)
        if code == 200 and data:
            try:
                d = json.loads(data.decode("utf-8", errors="ignore"))
            except Exception:
                d = None
            if isinstance(d, dict):
                for pu in extract_unpaywall_pdfs(d):
                    if pu not in pdfs:
                        pdfs.append(pu)

        pdfs = sorted(dict.fromkeys(pdfs), key=w1.pdf_url_priority)
        with lock:
            done_cnt += 1
            if code == 429:
                consec_429 += 1
                if consec_429 >= 8 and not aborted:
                    aborted = True
                    log("[Wave2 Resolver] Unpaywall circuit-breaker triggered; moving to verification!")
            else:
                consec_429 = 0
            if pdfs:
                c_copy = dict(c)
                c_copy["pdf_urls"] = pdfs
                resolved.append(c_copy)
            if done_cnt % 200 == 0 or done_cnt == len(targets):
                log(f"  [Wave2 Unpaywall] {done_cnt}/{len(targets)} queried | resolved={len(resolved)} ({time.time() - t0:.1f}s)")

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_one, c) for c in targets]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception:
                pass

    log(f"[Wave2 Resolver] Done in {time.time() - t0:.1f}s -> {len(resolved)}/{len(targets)} papers have downloadable PDFs")
    return resolved


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave-2 Cached Unpaywall Booster for T06/T10/T08 + Tier1-CNS")
    parser.add_argument("--workers", type=int, default=16, help="Verification/clone threads (default 16)")
    parser.add_argument("--upw-workers", type=int, default=12, help="Unpaywall resolver threads (default 12)")
    args = parser.parse_args()

    if not META_CACHE_PATH.exists():
        raise SystemExit(f"Missing cache: {META_CACHE_PATH}")

    log("=" * 72)
    log(f"Starting Wave-2 Cached Unpaywall Booster (workers={args.workers}, upw_workers={args.upw_workers})")
    log("=" * 72)

    cache = json.loads(META_CACHE_PATH.read_text())
    epmc_cands = cache["epmc_cands"]
    seen_repos, seen_titles, seen_dois = core.load_dedup_state()
    log(f"[Init] Cached EPMC={len(epmc_cands)} | Global VERIFIED dedup: repos={len(seen_repos)}, titles={len(seen_titles)}, dois={len(seen_dois)}")

    # Select ALL unresolved Strategy A EPMC DOIs matching (T06_CPS | T10_TDST | T08_BSWS | Tier1-CNS)
    # Prioritize untouched DOIs (index >= 959 in Round-1 sort order) AND under-50 theme matches first!
    unresolved = [c for c in epmc_cands if not c.get("pdf_urls") and c.get("doi")]
    unresolved_r1_order = sorted(
        unresolved,
        key=lambda c: (c.get("wave", 2), 0 if c.get("has_abs_gh") else 1, 0 if c.get("has_non_genomics") else 1),
    )

    targets: list[dict[str, Any]] = []
    tag_counts = collections.Counter()
    untouched_cnt = 0
    for idx, c in enumerate(unresolved_r1_order):
        pub_year = int(c.get("pub_year") or 0)
        venue = str(c.get("venue") or "")
        if pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
            continue
        doi = (c.get("doi") or "").strip().lower()
        nt = core.norm_title(c.get("title") or "")
        if nt in seen_titles or (doi and doi in seen_dois):
            continue
        tags, pref_hint = classify_wave2_target(c)
        if not tags:
            continue
        is_untouched = idx >= 959
        if is_untouched:
            untouched_cnt += 1
        c_mod = dict(c)
        c_mod["wave2_tags"] = tags
        c_mod["hint_theme"] = pref_hint
        c_mod["is_untouched"] = is_untouched
        targets.append(c_mod)
        for t in tags:
            tag_counts[t] += 1

    # Order targets: untouched under-50 themes first, then untouched Tier1-CNS, then remaining 347 previously-queried
    targets.sort(
        key=lambda c: (
            0 if c["is_untouched"] else 1,
            0 if any(t in ("T06_CPS", "T10_TDST", "T08_BSWS") for t in c["wave2_tags"]) else 1,
            0 if c.get("has_abs_gh") else 1,
        )
    )
    log(
        f"[Filter] Selected {len(targets)} unresolved EPMC DOIs ({untouched_cnt} untouched + {len(targets) - untouched_cnt} retry w/ landing-page parser) "
        f"| tags={dict(tag_counts)}"
    )

    # Resolve via 12-thread Unpaywall + IOPscience + bioRxiv/medRxiv early CDN conversion
    resolved = resolve_wave2_via_unpaywall(targets, max_workers=args.upw_workers)

    # Prioritize resolved verification queue: under-50 themes round-robin first, then Tier1-CNS!
    buckets: dict[str, collections.deque[dict[str, Any]]] = collections.defaultdict(collections.deque)
    for c in resolved:
        tags = c["wave2_tags"]
        if "T08_BSWS" in tags:
            buckets["T08_BSWS"].append(c)
        elif "T06_CPS" in tags:
            buckets["T06_CPS"].append(c)
        elif "T10_TDST" in tags:
            buckets["T10_TDST"].append(c)
        else:
            buckets["Tier1-CNS"].append(c)

    queue: list[dict[str, Any]] = []
    # Interleave under-50 themes first, then Tier1-CNS
    for order_group in (["T08_BSWS", "T06_CPS", "T10_TDST"], ["Tier1-CNS"]):
        while True:
            progressed = False
            for k in order_group:
                if buckets[k]:
                    queue.append(buckets[k].popleft())
                    progressed = True
            if not progressed:
                break

    q_by_host = collections.Counter(urllib.parse.urlparse(c["pdf_urls"][0]).netloc.lower() for c in queue)
    q_by_tag = collections.Counter(t for c in queue for t in c["wave2_tags"])
    log(f"[Wave2 Queue] total={len(queue)} | tags={dict(q_by_tag)} | top_hosts={dict(q_by_host.most_common(10))}")

    # Multi-threaded verification pool (16 threads, race-safe core.verify_and_store_seed)
    local_seen_repos, local_seen_titles, local_seen_dois = core.load_dedup_state()
    state_lock = threading.Lock()
    inflight_slugs: set[str] = set()
    counters = collections.Counter()
    by_venue = collections.Counter()
    by_year = collections.Counter()
    by_theme = collections.Counter()
    by_tag = collections.Counter()
    by_tier = collections.Counter()
    by_host = collections.Counter()
    verified_samples: list[dict[str, Any]] = []
    t_start = time.time()

    def _flush(final: bool = False) -> None:
        with state_lock:
            payload = {
                "status": "completed" if final else "running",
                "updated_utc": core.utc_now(),
                "elapsed_sec": round(time.time() - t_start, 1),
                "source_channel": "epmc_cached_wave2",
                "targets_selected": len(targets),
                "targets_untouched": untouched_cnt,
                "targets_by_tag": dict(tag_counts),
                "unpaywall_resolved_queue": len(queue),
                "queue_by_tag": dict(q_by_tag),
                "processed": counters["processed"],
                "skipped_dedup": counters["skipped_dedup"],
                "epmc_xml_rescues_attempted": counters["xml_attempted"],
                "epmc_xml_hints_found": counters["xml_found"],
                "verified_total": counters["verified"],
                "verified_by_year": dict(sorted(by_year.items())),
                "verified_by_tier": dict(sorted(by_tier.items())),
                "verified_by_theme_hint": dict(sorted(by_theme.items())),
                "verified_by_wave2_tag": dict(sorted(by_tag.items())),
                "verified_by_pdf_host": dict(by_host.most_common(20)),
                "verified_by_venue": dict(sorted(by_venue.items(), key=lambda kv: (-kv[1], kv[0]))),
                "sample_verified": verified_samples[:40],
            }
            tmp = SUMMARY_PATH.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
            tmp.replace(SUMMARY_PATH)

    def _process_one(c: dict[str, Any]) -> None:
        title = c["title"]
        venue = c["venue"]
        pub_year = int(c["pub_year"])
        doi = (c.get("doi") or "").strip().lower()
        if pub_year not in (2025, 2026) or venue not in core.VENUE_TIERS:
            return

        nt = core.norm_title(title)
        slug = core.make_slug(venue, pub_year, title)
        final_dir = core.PREFETCH_ROOT / slug

        with state_lock:
            if nt in local_seen_titles or (doi and doi in local_seen_dois) or slug in inflight_slugs:
                counters["skipped_dedup"] += 1
                return
            inflight_slugs.add(slug)

        try:
            if final_dir.exists():
                with state_lock:
                    local_seen_titles.add(nt)
                    if doi:
                        local_seen_dois.add(doi)
                    counters["skipped_dedup"] += 1
                return

            urls = list(c.get("pdf_urls") or [])
            if not urls:
                with state_lock:
                    counters["processed"] += 1
                return

            hint_repos = list(c.get("hint_repos") or [])
            pmcid = c.get("pmcid") or ""

            def _try(pdf_url: str, hints: list[str]) -> dict[str, Any] | None:
                host = urllib.parse.urlparse(pdf_url).netloc.lower()
                w1.THROTTLE.wait(host)
                cand_payload = {
                    "title": title,
                    "venue": venue,
                    "pub_year": pub_year,
                    "pdf_url": pdf_url,
                    "doi": doi,
                    "abstract": c.get("abstract") or "",
                    "hint_repos": hints,
                    "hint_theme": c.get("hint_theme") or "",
                }
                return core.verify_and_store_seed(
                    cand_payload,
                    "epmc_cached_wave2",
                    local_seen_repos,
                    local_seen_titles,
                    min_pages=5,
                )

            chosen_url = urls[0]
            rec = _try(chosen_url, hint_repos)

            # Fallback 1: try second PDF URL if available
            if rec is None and not final_dir.exists() and len(urls) >= 2:
                chosen_url = urls[1]
                rec = _try(chosen_url, hint_repos)

            # Fallback 2: Europe PMC fullTextXML GitHub/GitLab hint rescue
            if rec is None and not final_dir.exists() and pmcid and not hint_repos:
                with state_lock:
                    counters["xml_attempted"] += 1
                xml_hints = w1.fetch_epmc_fulltext_github_hints(pmcid)
                if xml_hints:
                    with state_lock:
                        counters["xml_found"] += 1
                    chosen_url = urls[0]
                    rec = _try(chosen_url, xml_hints)
                    if rec is None and not final_dir.exists() and len(urls) >= 2:
                        chosen_url = urls[1]
                        rec = _try(chosen_url, xml_hints)

            with state_lock:
                counters["processed"] += 1
                if rec:
                    if doi:
                        local_seen_dois.add(doi)
                    counters["verified"] += 1
                    by_venue[rec["venue"]] += 1
                    by_year[str(rec["pub_year"])] += 1
                    by_tier[rec["venue_tier"]] += 1
                    by_theme[rec.get("hint_theme") or "unknown"] += 1
                    for t in c["wave2_tags"]:
                        by_tag[t] += 1
                    host = urllib.parse.urlparse(chosen_url).netloc.lower()
                    by_host[host] += 1
                    verified_samples.append({
                        "slug": rec["slug"],
                        "venue": rec["venue"],
                        "venue_tier": rec["venue_tier"],
                        "pub_year": rec["pub_year"],
                        "repo_url": rec["repo_url"],
                        "hint_theme": rec.get("hint_theme", ""),
                        "wave2_tags": c["wave2_tags"],
                        "title": rec["title"][:110],
                    })
                    v_now = counters["verified"]
                    if v_now <= 15 or v_now % 10 == 0:
                        log(
                            f"  [W2 VERIFIED #{v_now:3d}] ({rec['pub_year']} | {rec['venue']} | {','.join(c['wave2_tags'])}) "
                            f"{rec['repo_url']} <- {rec['title'][:62]}"
                        )
                p_now = counters["processed"]
                should_flush = (p_now % 25 == 0)
                should_refresh = (p_now % 120 == 0)

            if should_refresh:
                g_repos, g_titles, g_dois = core.load_dedup_state()
                with state_lock:
                    local_seen_repos.update(g_repos)
                    local_seen_titles.update(g_titles)
                    local_seen_dois.update(g_dois)

            if should_flush:
                _flush(final=False)
                log(
                    f"[W2 Progress] {p_now}/{len(queue)} processed | VERIFIED={counters['verified']} "
                    f"| tags={dict(by_tag)} | xml={counters['xml_found']}/{counters['xml_attempted']} "
                    f"| skip_dedup={counters['skipped_dedup']} | elapsed={time.time() - t_start:.0f}s"
                )
        finally:
            with state_lock:
                inflight_slugs.discard(slug)

    _flush(final=False)
    log(f"[Wave2 Verify] Launching {len(queue)} resolved candidates across {args.workers} threads...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_process_one, c) for c in queue]
        for f in concurrent.futures.as_completed(futs):
            try:
                f.result()
            except Exception as e:
                log(f"[WARN] worker exception: {e}")

    _flush(final=True)
    log("=" * 72)
    log(
        f"WAVE-2 DONE! Processed={counters['processed']}/{len(queue)} | VERIFIED={counters['verified']} "
        f"| Year={dict(sorted(by_year.items()))} | Tier={dict(sorted(by_tier.items()))} "
        f"| Tags={dict(sorted(by_tag.items()))}"
    )
    log(f"Summary saved to {SUMMARY_PATH}")
    log("=" * 72)


if __name__ == "__main__":
    main()
