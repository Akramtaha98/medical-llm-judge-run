"""Vector redraw of Figure 1 (study design) and Figure 3 (claim flow). Text matches the manuscript; no data are computed here.
Usage: python3 code/make_flow_figures.py OUTDIR   -> fig_design.pdf, fig_flow.pdf (+ 600-dpi PNG)"""
import sys, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans", "font.size": 8})
C = {"blue": ("#DCEAF7", "#1F4E79"), "green": ("#E2EFDA", "#2E7D32"), "orange": ("#FCE4D6", "#C55A11"),
     "pink": ("#EBD0DC", "#8E2457"), "yellow": ("#FFF2CC", "#7F6000"), "red": ("#F4CCCC", "#A61C1C"),
     "purple": ("#D9D2E9", "#351C75"), "grey": ("#EEEEEE", "#666666")}

class Fig:
    def __init__(s, w, h, inches_w):
        s.fig = plt.figure(figsize=(inches_w, inches_w * h / w)); s.ax = s.fig.add_axes([0, 0, 1, 1])
        s.ax.set_xlim(0, w); s.ax.set_ylim(0, h); s.ax.axis("off")
        s.ax.add_patch(FancyBboxPatch((0.08, 0.08), w - 0.16, h - 0.16, boxstyle="round,pad=0,rounding_size=0.12",
                                      fc="none", ec="black", lw=0.8))
    def box(s, x, y, w, h, text, col, dashed=False, fs=8):
        f, e = C[col]
        s.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                      fc=f, ec=e, lw=1.0, ls="--" if dashed else "-"))
        s.ax.text(x, y, text, ha="center", va="center", fontsize=fs, linespacing=1.25)
    def diamond(s, x, y, w, h, text, col):
        f, e = C[col]
        s.ax.add_patch(Polygon([(x - w / 2, y), (x, y + h / 2), (x + w / 2, y), (x, y - h / 2)], fc=f, ec=e, lw=1.0))
        s.ax.text(x, y, text, ha="center", va="center", fontsize=8.5)
    def arrow(s, pts, dashed=False, label=None, lpos=None):
        xs, ys = zip(*pts)
        s.ax.plot(xs[:-1] + (xs[-1],), ys[:-1] + (ys[-1],), color="black", lw=0.9, ls="--" if dashed else "-", solid_capstyle="butt")
        s.ax.annotate("", xy=pts[-1], xytext=pts[-2], arrowprops=dict(arrowstyle="-|>", color="black", lw=0.9, shrinkA=0, shrinkB=0, mutation_scale=9))
        if label: s.ax.text(*lpos, label, fontsize=7.5, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=0.6))
    def save(s, out):
        s.fig.savefig(out + ".pdf"); s.fig.savefig(out + ".png", dpi=600); plt.close(s.fig)

def design(out):
    g = Fig(10.6, 17.3, 6.4); M = 4.2
    g.box(M, 16.0, 4.2, 1.25, "MedQuAD source documents\n(Cancer.gov, NIDDK, NHLBI)\nwith traceable URLs", "blue")
    g.box(M, 14.2, 4.2, 1.25, "Exclusions logged, near-duplicates\ngrouped, one question per document,\nfrozen split", "blue")
    g.box(M, 12.2, 4.2, 1.25, "100 test questions with\nfrozen source passages", "blue")
    g.box(8.6, 12.2, 3.2, 1.4, "12 development questions:\ncalibrate manual, prompts\nand parser", "grey", dashed=True)
    g.box(2.0, 9.9, 3.5, 1.4, "Set A: ordinary answers, half\nfrom Llama 3 8B and half\nfrom Qwen2.5 7B", "green")
    g.box(8.4, 9.9, 3.5, 1.4, "Set B: controlled pairs,\nsupported paraphrase plus\none minimal edit", "orange")
    g.box(2.0, 8.0, 3.5, 1.0, "Segmentation into\natomic claims", "green")
    g.box(M, 6.2, 3.6, 1.6, "Blinded human reference: two\nreviewers, third adjudicates\n(supported / unsupported /\nunassessable)", "pink")
    g.box(M, 4.5, 3.6, 1.2, "Judge runs: 2 judges x 3\nprompts x 3 seeds, plus\ngreedy reference arm", "yellow")
    g.diamond(M, 2.7, 3.6, 1.5, "Parser:\nexact label?", "yellow")
    g.box(8.6, 2.7, 3.4, 1.4, "Invalid output: counted as a\nmiss for detection, excluded\nfrom disagreement pairs", "red")
    g.box(M, 1.0, 3.6, 1.1, "Detection, prompt and seed\ndisagreement, stratified\nquestion-level bootstrap", "purple")
    g.arrow([(M, 15.375), (M, 14.825)]); g.arrow([(M, 13.575), (M, 12.825)])
    g.arrow([(5.6, 13.575), (5.6, 13.2), (8.6, 13.2), (8.6, 12.9)], dashed=True)
    g.arrow([(3.2, 11.575), (3.2, 11.0), (2.0, 11.0), (2.0, 10.6)])
    g.arrow([(5.2, 11.575), (5.2, 11.0), (8.4, 11.0), (8.4, 10.6)])
    g.arrow([(2.0, 9.2), (2.0, 8.5)])
    g.arrow([(2.0, 7.5), (2.0, 6.2), (2.4, 6.2)])
    g.arrow([(8.4, 9.2), (8.4, 6.2), (6.0, 6.2)])
    g.arrow([(M, 5.4), (M, 5.1)]); g.arrow([(M, 3.9), (M, 3.45)])
    g.arrow([(6.0, 2.7), (6.9, 2.7)], label="invalid", lpos=(6.45, 3.0))
    g.arrow([(M, 1.95), (M, 1.55)], label="valid", lpos=(M + 0.5, 1.75))
    g.arrow([(8.6, 2.0), (8.6, 1.0), (6.0, 1.0)])
    g.save(os.path.join(out, "fig_design"))

def flow(out):
    g = Fig(11.2, 14.3, 6.8); M = 4.8
    g.box(M, 13.0, 3.8, 1.3, "Question-passage\nrecords screened (n =\n2,480)", "blue")
    g.box(8.95, 13.0, 4.0, 1.7, "Excluded (n = 2,186): too long 985;\ntoo short 329; not selected for\ndocument 673; duplicate question\n179; near-duplicate passage 20", "red", fs=7.5)
    g.box(M, 11.1, 3.8, 1.2, "Eligible questions\n(n = 294)", "blue", fs=9)
    g.box(8.95, 11.1, 4.0, 1.2, "Reserve, held back and\nnot used (n = 182)", "grey", fs=9)
    g.box(M, 9.3, 3.8, 1.2, "Selected (n = 112): test\n100, development 12", "blue")
    g.box(2.4, 6.8, 4.2, 1.9, "Set A: 100 test questions, 197\natomic claims; 17\nrefusal-type claims excluded;\n180 scored", "green", fs=7.8)
    g.box(8.6, 6.8, 4.4, 1.9, "Set B: 100 pairs built, 200\nclaims (one supported\nparaphrase and one edited\nclaim per pair)", "orange", fs=7.8)
    g.box(M, 4.4, 3.8, 1.5, "Adjudicated reference (n =\n380): supported 273,\nunsupported 107,\nunassessable 0", "pink", fs=7.8)
    g.box(M, 2.6, 3.8, 1.2, "Judge calls expected\n9,120; valid 9,120;\ninvalid 0", "yellow")
    g.box(M, 0.9, 3.8, 1.0, "Analysed: 380 claims\n(Set A 180, Set B 200)", "purple")
    g.arrow([(M, 12.35), (M, 11.7)]); g.arrow([(M + 1.9, 13.0), (6.95, 13.0)])
    g.arrow([(M, 10.5), (M, 9.9)]); g.arrow([(M + 1.9, 11.1), (6.95, 11.1)])
    g.arrow([(3.9, 8.7), (3.9, 8.2), (2.4, 8.2), (2.4, 7.75)])
    g.arrow([(5.7, 8.7), (5.7, 8.2), (8.6, 8.2), (8.6, 7.75)])
    g.arrow([(2.4, 5.85), (2.4, 4.4), (2.9, 4.4)])
    g.arrow([(8.6, 5.85), (8.6, 4.4), (6.7, 4.4)])
    g.arrow([(M, 3.65), (M, 3.2)]); g.arrow([(M, 2.0), (M, 1.4)])
    g.save(os.path.join(out, "fig_flow"))

if __name__ == "__main__":
    o = sys.argv[1] if len(sys.argv) > 1 else "."; os.makedirs(o, exist_ok=True); design(o); flow(o)
