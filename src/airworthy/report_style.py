"""The style sheet of the HTML report: screen, phone and A4 print."""

CSS = """
:root{--ink:#16222f;--soft:#526070;--line:#dfe5ec;--bg:#f2f5f9;--card:#fff;--navy:#14263d;
--A:#1b7f4b;--B:#4a7a12;--C:#9a5b00;--D:#c2470c;--F:#b3261e}
*{box-sizing:border-box;-webkit-print-color-adjust:exact;print-color-adjust:exact}
html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Segoe UI",system-ui,-apple-system,Roboto,sans-serif;
overflow-wrap:break-word}
main{max-width:940px;margin:0 auto;padding:36px 20px 64px}
h1,h2,h3,p,ul,ol{margin:0}
ul,ol{padding:0;list-style:none}
h2{font-size:1.35rem;line-height:1.3;margin:44px 0 4px;letter-spacing:-.01em}
h3{font-size:1.05rem;line-height:1.4}
a{color:#1f5fa8}
code{font-family:Consolas,ui-monospace,Menlo,monospace;font-size:.9em;overflow-wrap:anywhere}
.soft{color:var(--soft);font-size:.93rem}
.lead{color:var(--soft);margin-bottom:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;box-shadow:0 1px 2px rgba(20,38,61,.05)}

.top{display:flex;justify-content:space-between;align-items:baseline;gap:4px 20px;flex-wrap:wrap;margin-bottom:16px}
.top h1{font-size:1.2rem;min-width:0;overflow-wrap:anywhere}
.top h1 span{color:var(--soft);font-weight:400}

.hero{background:var(--navy);color:#fff;border-radius:18px;padding:32px 34px 28px}
.hero-row{display:flex;gap:36px;align-items:center;justify-content:space-between}
.answer{min-width:0}
.ask{color:#b9c8da;font-size:.95rem}
.answer h2{font-size:2.1rem;line-height:1.18;margin:4px 0 10px;letter-spacing:-.02em}
.answer .why{color:#dce5ef;margin-top:6px}
.score{flex:none;text-align:center;background:#fff;color:var(--ink);border-radius:16px;padding:16px 22px 14px;min-width:190px}
.score .number{font-size:4.6rem;line-height:1;font-weight:700;letter-spacing:-.04em}
.score .of{color:var(--soft);font-size:.95rem;margin-top:2px}
.score .grade{display:block;margin-top:10px;border-radius:8px;color:#fff;font-weight:600;padding:4px 10px}
.score.none .number{font-size:1.7rem;letter-spacing:0;padding:14px 0 6px}
.band-A{background:var(--A)}.band-B{background:var(--B)}.band-C{background:var(--C)}
.band-D{background:var(--D)}.band-F{background:var(--F)}

.scale{margin-top:26px}
.marker{position:relative;height:30px}
.marker b{position:absolute;bottom:7px;transform:translateX(-50%);background:#fff;color:var(--ink);border-radius:7px;
padding:0 9px;font-size:.95rem;line-height:1.5}
.marker b:after{content:"";position:absolute;left:50%;top:100%;margin-left:-6px;border:6px solid transparent;
border-bottom:0;border-top-color:#fff}
.bands{display:flex;gap:2px}
.bands div{min-width:0}
.bands span{display:block;height:24px;line-height:24px;text-align:center;font-size:.85rem;font-weight:700;color:#fff}
.bands div:first-child span{border-radius:7px 0 0 7px}.bands div:last-child span{border-radius:0 7px 7px 0}
.bands .here span{box-shadow:0 0 0 2px #fff;position:relative}
.bands small{display:block;color:#b9c8da;font-size:.78rem;margin-top:5px}
.scale p{color:#dce5ef;font-size:.93rem;margin-top:6px}

.note{background:#fff7e3;border:1px solid #efd9a4;border-left:5px solid var(--C);padding:10px 16px;margin-top:12px;border-radius:8px}
.note ul{list-style:disc;padding-left:20px}

.steps{counter-reset:step}
.steps li{counter-increment:step;display:grid;grid-template-columns:30px 1fr auto;gap:4px 14px;padding:12px 18px;
align-items:center;border-bottom:1px solid var(--line)}
.steps li:last-child{border-bottom:0}
.steps li:before{content:counter(step);width:30px;height:30px;border-radius:50%;background:var(--navy);color:#fff;
font-weight:700;line-height:30px;text-align:center}
.steps .do{font-weight:600}
.command{margin-top:12px;padding:16px 20px;border-left:5px solid #1f5fa8}
.command pre{margin:10px 0;background:var(--navy);color:#fff;border-radius:8px;padding:11px 15px;white-space:pre-wrap;
overflow-wrap:anywhere}

table{width:100%;border-collapse:separate;border-spacing:0;font-size:.95rem}
.sum{overflow:hidden}
.sum th,.sum td{padding:9px 18px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle}
.sum tr:last-child>*{border-bottom:0}
.sum th{font-weight:400}.sum th small{display:block;color:var(--soft);font-size:.84rem}
.sum .points{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;white-space:nowrap;width:84px}
.sum .track{width:36%}
.bar{display:block;height:13px;background:#e9eef4;border-radius:3px;position:relative;overflow:hidden}
.bar i{position:absolute;top:0;bottom:0;background:var(--D)}
.bar i.kept{background:#3c5f8a}.bar i.held{background:#75808d}
.sum .total>*{font-weight:700;background:#f5f8fb;font-size:1.05rem}

.chip{display:inline-block;border-radius:99px;padding:1px 10px;font-size:.82rem;font-weight:600;white-space:nowrap;
border:1px solid var(--line);background:#eef1f5;color:#3d4957}
.chip.pass{background:#e4f4ea;border-color:#add8be;color:#135f37}
.chip.gap{background:#fde9e7;border-color:#f0b9b4;color:#961c15}
.chip.possible{background:#fff2d2;border-color:#e6c77c;color:#744500}
.chip.unknown{background:#e9edf2;border:1px dashed #75808d;color:#3d4957}
.chip.easy{background:#e5effb;border-color:#b0cdee;color:#164c8a}
.chip.sev-critical{background:#7d1510;border-color:#7d1510;color:#fff}
.chip.sev-high{background:var(--F);border-color:var(--F);color:#fff}
.chip.sev-medium{background:var(--C);border-color:var(--C);color:#fff}
.chip.sev-low{background:#526070;border-color:#526070;color:#fff}

.key{display:grid;grid-template-columns:1fr 1fr;gap:5px 24px;margin:0 0 14px;color:var(--soft);font-size:.9rem}
.key .chip{margin-right:6px}
.checks li{display:grid;grid-template-columns:1fr auto;gap:2px 18px;padding:13px 18px;border-bottom:1px solid var(--line);align-items:center}
.checks li:last-child{border-bottom:0}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.checks .chips{justify-content:flex-end}
.checks .soft{grid-column:1/-1}

.finding{margin-top:14px;padding:20px 22px}
.finding .head{display:flex;justify-content:space-between;gap:6px 16px;align-items:flex-start;flex-wrap:wrap}
.finding .head h3{font-size:1.15rem}
.finding .answered{font-weight:600;margin:2px 0 10px}
.finding p+p{margin-top:6px}
.finding .what{margin-top:14px;padding-top:12px;border-top:1px solid var(--line)}
.finding .places+.how{margin-top:12px}
.places{margin-top:8px}
.places li{display:grid;grid-template-columns:minmax(0,2fr) minmax(0,3fr);gap:2px 16px;padding:7px 12px;background:#f5f8fb;border-radius:8px;margin-top:5px;align-items:center}
.places .soft{grid-column:2;font-size:.87rem}
.small p+p{margin-top:8px}
.small+.lead{margin-top:14px}

@media(max-width:640px){
main{padding:20px 14px 44px}
h2{font-size:1.22rem;margin-top:34px}
.hero{padding:22px 20px 20px;border-radius:14px}
.hero-row{flex-direction:column;align-items:stretch;gap:20px}
.answer h2{font-size:1.7rem}
.marker b{padding:0 6px}
.score{display:grid;grid-template-columns:auto 1fr;gap:0 14px;align-items:center;text-align:left;padding:12px 16px}
.score .number{font-size:3.5rem}.score .of{margin:0}.score .grade{grid-column:1/-1;text-align:center}
.score.none{display:block}
.steps li{grid-template-columns:30px 1fr;padding:12px 14px}.steps .chips{grid-column:2}
.key{grid-template-columns:1fr}
.sum .track{display:none}.sum th,.sum td{padding:9px 14px}
.checks li{grid-template-columns:1fr;gap:6px;padding:13px 14px}.checks .chips{justify-content:flex-start}
.finding{padding:16px 15px}
.places li{grid-template-columns:minmax(0,1fr);gap:5px}.places .soft{grid-column:1}
}
@page{size:A4;margin:13mm 12mm}
@media print{
html{font-size:13px}
body{background:#fff;font-size:1rem;line-height:1.45}
main{max-width:none;padding:0}
h2{margin-top:22px}
h2,h3,.lead,.key,.head,.answered,.what,.how{break-after:avoid}
.card,.note,.finding{box-shadow:none}
.hero,.note,.command,.key,.finding,.steps li,.checks li,.places li,tr,p{break-inside:avoid}
p{orphans:3;widows:3}
.hero{padding:24px 26px 20px}
a{color:inherit;text-decoration:none}
.jump{display:none}
.checks,.steps{-webkit-box-decoration-break:clone;box-decoration-break:clone}
.finding{padding:16px 18px}.places li{padding:4px 10px;margin-top:3px}.checks li{padding:9px 16px}.steps li{padding:6px 16px}
}
"""
