"""Portable, static SVG with no third-party graphics library."""
from math import ceil


def render(rows):
    W, H = 820, 325
    left, top, right, bottom = 54, 72, 26, 42
    hi = max(10, ceil(max(r[m] for r in rows for m in ("actual","ridge","naive")) / 10)*10)
    x = lambda i: left + (W-left-right)*i/max(1,len(rows)-1)
    y = lambda n: H-bottom-(H-top-bottom)*n/hi
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title description">',
             '<title id="title">Daily orders: forecasts and observations</title>',
             '<desc id="description">Predictions from consecutive forecast blocks. Dashed vertical lines mark new forecasts.</desc>',
             '<rect width="100%" height="100%" fill="#faf8f3"/>',
             '<g font-family="system-ui,sans-serif" fill="#222e32">',
             '<text x="54" y="27" font-size="19" font-weight="700">Daily demand, out of sample</text>',
             '<text x="54" y="51" font-size="13">Units ordered  ·  dashed vertical lines separate forecast origins</text>']
    for k in range(5):
        val = hi * k / 4
        parts += [f'<path d="M {left} {y(val)} H {W-right}" stroke="#deddd6"/>',
                  f'<text x="{left-8}" y="{y(val)+4}" text-anchor="end" font-size="11">{val:g}</text>']
    for i, row in enumerate(rows):
        if i and row["lead"] == 1:
            parts.append(f'<path d="M {x(i-.5):.2f} {top} V {H-bottom}" stroke="#92999c" stroke-dasharray="3 4"/>')
    for key, name, color, width, pos in [("naive","Seasonal naïve","#ad6946",1.3,630),
                                         ("ridge","Ridge","#157b73",2.0,547),
                                         ("actual","Observed","#22353e",1.7,443)]:
        points = " ".join(f"{x(i):.2f},{y(r[key]):.2f}" for i,r in enumerate(rows))
        parts.extend([f'<polyline points="{points}" stroke="{color}" stroke-width="{width}" fill="none"/>',
                      f'<path d="M {pos} 23 h 15" stroke="{color}" stroke-width="3"/>',
                      f'<text x="{pos+20}" y="27" font-size="12">{name}</text>'])
    for idx, anchor in [(0,"start"),(len(rows)-1,"end")]:
        parts.append(f'<text x="{x(idx):.2f}" y="{H-18}" text-anchor="{anchor}" font-size="12">{rows[idx]["date"]}</text>')
    return "\n".join(parts+["</g></svg>"])


def render_leads(scores):
    """Bar pairs make the sample size and lead-specific error easy to audit."""
    groups = sorted((int(k), v) for k, v in scores["by_lead"].items())
    ymax = max(1, ceil(max(v[m]["mae"] for _, v in groups for m in ("ridge", "naive")) / 4) * 4)
    left, span, top, baseline = 50, 730, 72, 254
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 300" role="img" aria-labelledby="bars">',
             '<title id="bars">Mean absolute error by forecast lead, in units</title>',
             '<rect width="820" height="300" fill="#faf8f3"/>',
             '<g font-family="system-ui,sans-serif" fill="#22353e">',
             '<text x="50" y="28" font-size="19" font-weight="700">How far ahead is the forecast?</text>',
             '<text x="50" y="50" font-size="13">Mean absolute error, units per day  ·  lower is better</text>',
             '<rect x="510" y="18" width="12" height="12" fill="#157b73"/><text x="529" y="29" font-size="13">Ridge</text>',
             '<rect x="617" y="18" width="12" height="12" fill="#ad6946"/><text x="636" y="29" font-size="13">Seasonal naïve</text>']
    for i in range(5):
        val = ymax * i / 4
        y = baseline-(baseline-top)*val/ymax
        parts.append(f'<path d="M {left} {y:.2f} h {span}" stroke="#deddd6"/><text x="42" y="{y+4:.2f}" text-anchor="end" font-size="11">{val:g}</text>')
    width = span/len(groups)
    for i, (lead, values) in enumerate(groups):
        center = left+width*(i+.5)
        for offset, model, color in [(-.28, "ridge", "#157b73"), (.02,"naive","#ad6946")]:
            val = values[model]["mae"]
            h = val/ymax*(baseline-top)
            parts.append(f'<rect x="{center+offset*width:.2f}" y="{baseline-h:.2f}" width="{width*.26:.2f}" height="{h:.2f}" fill="{color}"><title>Day {lead}, {model}: {val:.2f}</title></rect>')
        if len(groups) <= 24 or i % ceil(len(groups)/18) == 0:
            parts.append(f'<text x="{center:.2f}" y="272" text-anchor="middle" font-size="10">{lead}</text>')
    parts.append('<text x="415" y="291" text-anchor="middle" font-size="12">Days ahead of issue date</text></g></svg>')
    return "\n".join(parts)
