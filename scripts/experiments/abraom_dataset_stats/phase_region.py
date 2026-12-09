#!/usr/bin/env python3
"""Phase the ABraOM/SABE NOTCH1 region with Beagle 5.5 against public reference panels.

The ABraOM VCF is a PLINK 1.9 export: unphased, contig "9", and with REF/ALT swapped at
sites where the reference allele is the minor one. This script

1. fixes REF/ALT against the hg38 sequence of the region (flipping genotypes 0<->1),
2. for each reference panel (1kgp: 1000 Genomes high coverage, 3202 samples; hgdp1kgp: the
   gnomAD HGDP + 1kGP SHAPEIT5 panel, 4091 samples incl. Native American groups), builds a
   reference restricted to the ABraOM markers; markers absent from the panel are written as
   0|0 (both are WGS, so absence means homozygous reference) so that Beagle keeps every marker,
3. validation run per panel: the 1kGP trio children enter unphased, the children and their
   parents are removed from the reference, and the switch error rate is measured against the
   trio-informed phase of the 1kGP panel (the same truth and children for every panel),
4. production run per panel: phases ABraOM against the full panel,
5. checks that Beagle did not change any observed genotype.

Outputs go to --out-dir (default data/abraom/phased, which is git-ignored). Individual-level
data never leaves that directory.

External inputs (all public, see README): Beagle jar, PLINK GRCh38 genetic map for chr9,
the chr9 phased panels restricted to the region, the 1kGP pedigree, the hg38 sequence of
the region (Ensembl REST).
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pysam

HG38_CHR9_LENGTH = 138394717
FLIP = {"0": "1", "1": "0"}


def pick(path: Path | None, pattern: str, what: str) -> Path:
    if path is not None:
        return path
    hits = sorted(glob.glob(pattern))
    if len(hits) != 1:
        raise SystemExit(f"Expected one {what} matching {pattern!r}, found {hits}; pass it explicitly.")
    return Path(hits[0])


def load_reference_sequence(path: Path) -> tuple[str, int]:
    """Plain-text sequence named like chr9_<start>_<end>.txt (Ensembl REST output)."""
    start = int(path.stem.split("_")[1])
    return path.read_text(encoding="utf-8").strip().upper(), start


def read_target(vcf: Path, seq: str, seq_start: int):
    """Markers (pos, ref, alt), unphased genotype strings per sample, and how many were flipped."""
    vf = pysam.VariantFile(str(vcf))
    samples = list(vf.header.samples)
    markers, rows, flipped = [], [], 0
    for rec in vf:
        ref, alt = rec.ref, rec.alts[0]
        at = lambda a: seq[rec.pos - seq_start: rec.pos - seq_start + len(a)]
        flip = at(ref) != ref
        if flip:
            if at(alt) != alt:
                raise SystemExit(f"Neither allele of {rec.pos} {ref}>{alt} matches hg38")
            ref, alt = alt, ref
            flipped += 1
        gts = []
        for s in samples:
            gt = rec.samples[s]["GT"]
            if gt is None or None in gt:
                gts.append("./.")
                continue
            a = [str(x) for x in gt]
            if flip:
                a = [FLIP[x] for x in a]
            gts.append("/".join(sorted(a)))
        markers.append((rec.pos, rec.id or ".", ref, alt))
        rows.append(gts)
    return samples, markers, rows, flipped


def read_panel(vcf: Path, markers):
    """Phased 1kGP genotypes at the target markers; 0|0 where 1kGP has no such allele."""
    vf = pysam.VariantFile(str(vcf))
    samples = list(vf.header.samples)
    wanted = {(p, r, a): i for i, (p, _, r, a) in enumerate(markers)}
    found = {}
    for rec in vf.fetch("chr9", markers[0][0] - 1, markers[-1][0] + 1):
        for ai, alt in enumerate(rec.alts or (), start=1):
            i = wanted.get((rec.pos, rec.ref, alt))
            if i is None:
                continue
            gts = []
            for s in samples:
                g = rec.samples[s]["GT"]
                gts.append("|".join("1" if x == ai else "0" for x in g))
            found[i] = gts
    zero = ["0|0"] * len(samples)
    rows = [found.get(i, zero) for i in range(len(markers))]
    return samples, rows, len(found)


def write_vcf(path: Path, samples, markers, rows, cols=None) -> Path:
    """Write a VCF (bgzipped + tabix) with the chosen sample columns."""
    cols = range(len(samples)) if cols is None else cols
    names = [samples[c] for c in cols]
    plain = path.with_suffix("")  # x.vcf.gz -> x.vcf
    with plain.open("w", encoding="utf-8") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write(f"##contig=<ID=chr9,length={HG38_CHR9_LENGTH},assembly=GRCh38>\n")
        fh.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t" + "\t".join(names) + "\n")
        for (pos, vid, ref, alt), gts in zip(markers, rows):
            fh.write(f"chr9\t{pos}\t{vid}\t{ref}\t{alt}\t.\tPASS\t.\tGT\t" + "\t".join(gts[c] for c in cols) + "\n")
    pysam.tabix_index(str(plain), preset="vcf", force=True)  # writes x.vcf.gz(+.tbi), removes x.vcf
    return path


def run_beagle(jar: Path, gt: Path, ref: Path, gmap: Path, out_prefix: Path, threads: int, mem_gb: int) -> Path:
    cmd = [
        "java", f"-Xmx{mem_gb}g", "-jar", str(jar),
        f"gt={gt}", f"ref={ref}", f"map={gmap}", f"out={out_prefix}",
        "impute=false", "seed=20261209", f"nthreads={threads}",
    ]
    print("  $", " ".join(cmd))
    subprocess.run(cmd, check=True)
    result = out_prefix.with_name(out_prefix.name + ".vcf.gz")
    pysam.tabix_index(str(result), preset="vcf", force=True)
    return result


def read_phased(path: Path):
    vf = pysam.VariantFile(str(path))
    samples = list(vf.header.samples)
    pos, h = [], []
    for rec in vf:
        pos.append((rec.pos, rec.ref, rec.alts[0]))
        h.append([rec.samples[s]["GT"] for s in samples])
    return samples, pos, h


def switch_errors(truth, est):
    """Switch errors between consecutive heterozygous sites of one sample (lists of (a, b))."""
    orient = [t[0] == e[0] for t, e in zip(truth, est) if t[0] != t[1]]
    return sum(a != b for a, b in zip(orient, orient[1:])), max(len(orient) - 1, 0)


PANELS = {  # name -> glob under --external-dir
    "1kgp": "1kgp/1kgp_chr9_*.vcf.gz",
    "hgdp1kgp": "hgdp1kgp/hgdp1kgp_chr9_*.vcf.gz",
}


def validate(name, out, jar, gmap, args, markers, t_samples, t_rows, panel_samples, panel_rows,
             truth_samples, truth_rows, ped_df):
    """Switch error of the 1kGP trio children phased against `panel` minus the trio members."""
    tidx = {s: i for i, s in enumerate(truth_samples)}
    in_truth = set(truth_samples)
    trios = ped_df[ped_df.SampleID.isin(in_truth) & ped_df.FatherID.isin(in_truth) & ped_df.MotherID.isin(in_truth)]
    held = set(trios.SampleID) | set(trios.FatherID) | set(trios.MotherID)
    kids = list(trios.SampleID)
    ref_cols = [i for i, s in enumerate(panel_samples) if s not in held]
    val_ref = write_vcf(out / "validation.ref.vcf.gz", panel_samples, markers, panel_rows, ref_cols)
    unph = [[g.replace("|", "/") if g[0] <= g[2] else f"{g[2]}/{g[0]}" for g in row] for row in truth_rows]
    rows = [tr + [u[tidx[k]] for k in kids] for tr, u in zip(t_rows, unph)]
    val_gt = write_vcf(out / "validation.gt.vcf.gz", t_samples + kids, markers, rows)
    print(f"[{name}] validation: {len(kids)} 1kGP trio children against {len(ref_cols)} panel samples")
    val_out = run_beagle(jar, val_gt, val_ref, gmap, out / "validation.phased", args.threads, args.mem_gb)

    e_samples, _, e_h = read_phased(val_out)
    e_idx = {s: i for i, s in enumerate(e_samples)}
    pop = ped_df.set_index("SampleID")["Superpopulation"]
    per = []
    for k in kids:
        truth = [tuple(int(x) for x in row[tidx[k]].split("|")) for row in truth_rows]
        est = [tuple(r[e_idx[k]]) for r in e_h]
        sw, n = switch_errors(truth, est)
        per.append({"sample": k, "superpopulation": pop[k], "switches": sw, "het_pairs": n})
    per = pd.DataFrame(per)
    by_pop = per.groupby("superpopulation")[["switches", "het_pairs"]].sum()
    by_pop.loc["ALL"] = per[["switches", "het_pairs"]].sum()
    by_pop["switch_error_rate"] = by_pop.switches / by_pop.het_pairs
    by_pop["children_without_switch"] = per.groupby("superpopulation").switches.apply(lambda x: int((x == 0).sum()))
    by_pop.loc["ALL", "children_without_switch"] = int((per.switches == 0).sum())
    by_pop.insert(0, "panel", name)
    by_pop.to_csv(out / "validation_switch_error.tsv", sep="\t")
    print(by_pop.to_string())
    return by_pop, {"children": len(kids), "ref_samples": len(ref_cols),
                    "switch_error_rate": float(by_pop.loc["ALL", "switch_error_rate"]),
                    "children_without_switch": int(by_pop.loc["ALL", "children_without_switch"])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/abraom"))
    ap.add_argument("--external-dir", type=Path, default=Path("data/external"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/abraom/phased"))
    ap.add_argument("--vcf", type=Path)
    ap.add_argument("--panels", nargs="+", default=list(PANELS), choices=list(PANELS))
    ap.add_argument("--pedigree", type=Path)
    ap.add_argument("--map", type=Path)
    ap.add_argument("--beagle", type=Path)
    ap.add_argument("--hg38", type=Path, help="Region sequence, chr9_<start>_<end>.txt")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--mem-gb", type=int, default=3)
    ap.add_argument("--skip-validation", action="store_true")
    args = ap.parse_args()

    ext = args.external_dir
    vcf = pick(args.vcf, str(args.data_dir / "*NOTCH1*.vcf"), "ABraOM VCF")
    ped = pick(args.pedigree, str(ext / "1kgp" / "*ped_population.txt"), "1kGP pedigree")
    gmap = pick(args.map, str(ext / "genetic_map" / "chr_in_chrom_field" / "plink.chrchr9.GRCh38.map"), "chr9 map")
    jar = pick(args.beagle, str(ext / "beagle" / "beagle.*.jar"), "Beagle jar")
    hg38 = pick(args.hg38, str(ext / "hg38" / "chr9_*.txt"), "hg38 region sequence")
    out_root = args.out_dir
    out_root.mkdir(parents=True, exist_ok=True)

    seq, seq_start = load_reference_sequence(hg38)
    t_samples, markers, t_rows, flipped = read_target(vcf, seq, seq_start)
    print(f"ABraOM: {len(t_samples)} samples, {len(markers)} markers, {flipped} REF/ALT fixed against hg38")
    target_vcf = write_vcf(out_root / "abraom_notch1.fixed.unphased.vcf.gz", t_samples, markers, t_rows)
    info = {"abraom_samples": len(t_samples), "markers": len(markers), "ref_alt_fixed": flipped,
            "beagle": jar.name, "panels": {}}

    # validation truth: trio-informed phase of the 1kGP panel, for every panel
    truth_samples, truth_rows, _ = read_panel(pick(None, str(ext / PANELS["1kgp"]), "1kGP panel"), markers)
    ped_df = pd.read_csv(ped, sep=r"\s+", dtype=str)
    summaries = []

    for name in args.panels:
        panel = pick(None, str(ext / PANELS[name]), f"{name} panel region")
        out = out_root / name
        out.mkdir(exist_ok=True)
        p_samples, p_rows, n_in_panel = read_panel(panel, markers)
        print(f"[{name}] {len(p_samples)} samples, {n_in_panel} of the markers present (rest written as 0|0)")
        pinfo = {"panel_file": panel.name, "panel_samples": len(p_samples), "markers_in_panel": n_in_panel}

        if not args.skip_validation:
            by_pop, pinfo["validation"] = validate(name, out, jar, gmap, args, markers, t_samples, t_rows,
                                                   p_samples, p_rows, truth_samples, truth_rows, ped_df)
            summaries.append(by_pop)

        ref = write_vcf(out / "ref.vcf.gz", p_samples, markers, p_rows)
        phased = run_beagle(jar, target_vcf, ref, gmap, out / "abraom_notch1.phased", args.threads, args.mem_gb)

        # Beagle must not alter observed genotypes (it only fills missing calls and assigns phase)
        _, ph_pos, ph_h = read_phased(phased)
        assert [(p, r, a) for p, _, r, a in markers] == ph_pos, "marker set changed"
        changed = missing = 0
        for row, prow in zip(t_rows, ph_h):
            for g, h in zip(row, prow):
                if g == "./.":
                    missing += 1
                elif "/".join(sorted(str(x) for x in h)) != g:
                    changed += 1
        pinfo.update({"genotypes_changed": changed, "missing_calls_imputed": missing,
                      "phased_vcf": str(phased.relative_to(out_root))})
        print(f"[{name}] observed genotypes changed: {changed}; missing calls filled: {missing}; {phased}")
        info["panels"][name] = pinfo

    if len(args.panels) > 1:
        a, b = args.panels[:2]
        _, _, ha = read_phased(out_root / a / "abraom_notch1.phased.vcf.gz")
        _, _, hb = read_phased(out_root / b / "abraom_notch1.phased.vcf.gz")
        sw = n = 0
        for j in range(len(t_samples)):
            s, k = switch_errors([r[j] for r in ha], [r[j] for r in hb])
            sw, n = sw + s, n + k
        info["abraom_phase_discordance"] = {"panels": [a, b], "switches": sw, "het_pairs": n, "rate": sw / n}
        print(f"ABraOM phase discordance {a} vs {b}: {sw}/{n} = {sw / n:.4f} switches per het pair")
    if summaries:
        pd.concat(summaries).to_csv(out_root / "validation_switch_error.tsv", sep="\t")
    (out_root / "phasing_info.json").write_text(json.dumps(info, indent=2, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
