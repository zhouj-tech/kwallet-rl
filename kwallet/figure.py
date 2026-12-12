"""Render a static, data-driven GitHub figure with no plotting dependency."""

from .report import ROOT, COUNTS, transfer_tables


def draw():
    data = {(r["panel"], r["target"]): r for r in transfer_tables()["rq2_summary"]}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="422" viewBox="0 0 1060 422" role="img" aria-labelledby="title desc">',
        '<title id="title">Transfer to unseen wallet counts</title>',
        '<desc id="desc">Multi-count minus single-count training. At both resource settings, only 8 and 18 wallets pass the four-target Holm threshold.</desc>',
        '<rect width="1060" height="422" rx="14" fill="#f7f9fc"/>',
        '<g font-family="DejaVu Sans, Arial, sans-serif">',
    ]

    def text(x, y, label, size=16, color="#172d44", weight=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" font-weight="{weight}" fill="{color}">{label}</text>'
        )

    def line(x, y, u, v, color="#d7dfe7", width=1):
        svg.append(
            f'<line x1="{x:.2f}" y1="{y}" x2="{u:.2f}" y2="{v}" stroke="{color}" stroke-width="{width}"/>'
        )

    text(32, 37, "How much does multi-count training help?", 25, weight=700)
    text(
        32,
        65,
        "Change in net proceeds as a share of incoming value, in percentage points",
        17,
        "#495f72",
    )
    line(32, 85, 1028, 85)
    line(530, 101, 530, 350)
    for label, offset, heading, color, lo, hi, ticks in [
        ("w2", 32, "Fixed capacity per wallet", "#006b68", -4, 14, (-4, 0, 4, 8, 12)),
        ("c", 558, "Fixed total collateral", "#55459a", -5, 42, (0, 10, 20, 30, 40)),
    ]:
        text(offset, 118, heading, 20, color, 700)
        row = data[label, "equal"]
        caption = "w = 50" if label == "w2" else "C = 1,200"
        text(
            offset,
            143,
            f"{caption}   ·   {row['n']} pairs   ·   four-count mean {row['mean']:+.2f} pp",
            16,
            "#455869",
        )

        def pos(x):
            return offset + 60 + 305 * (x - lo) / (hi - lo)

        for tick in ticks:
            line(
                pos(tick),
                162,
                pos(tick),
                326,
                "#8fa0b2" if tick == 0 else "#d8e1eb",
                1.6 if tick == 0 else 1,
            )
            text(round(pos(tick), 2), 349, str(tick), 15, "#465b71", align="middle")
        for j, k in enumerate(COUNTS):
            r = data[label, str(k)]
            y = 181 + j * 42
            text(offset, y + 6, f"k={k}", 16, weight=600)
            a, b, m = pos(r["lower"]), pos(r["upper"]), pos(r["mean"])
            line(a, y, b, y, color, 3)
            for x in (a, b):
                line(x, y - 6, x, y + 6, color, 2)
            fill = color if r["holm"] < 0.05 else "#f7f9fc"
            svg.append(
                f'<circle cx="{m:.2f}" cy="{y}" r="6.2" stroke="{color}" stroke-width="3" fill="{fill}"/>'
            )
            digits = 4 if abs(r["mean"]) < 0.01 else 2
            text(offset + 463, y + 6, f"{r['mean']:+.{digits}f}", 17, color, 700, "end")
    line(32, 368, 1028, 368)
    text(
        32,
        399,
        "Bars show pointwise 95% paired t intervals. Filled points pass Holm correction within each panel.",
        16,
        "#405772",
    )
    return "\n".join(svg + ["</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "docs" / "transfer.svg").write_text(draw(), encoding="utf-8")
