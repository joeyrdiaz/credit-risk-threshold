"""Static HTML report, for anyone who does not want to run Streamlit."""
import base64
import json

import pandas as pd

from src import config as C


def _img(p):
    return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}" style="max-width:100%">'


def main(reports=C.REPORTS_DIR):
    m = json.loads((reports / "metrics.json").read_text())
    ch = m["champion"]; t = m["threshold"]; s = m["models"][ch["model"]][ch["calibration"]]
    rows = []
    for name, v in m["models"].items():
        for k in ["uncalibrated", "platt", "isotonic"]:
            rows.append({"model": name, "calibration": k, **{x: round(v[k][x], 4) for x in ["roc_auc", "pr_auc", "brier", "ece"]}})
    html = f"""<html><head><meta charset="utf-8"><title>Credit risk threshold report</title>
<style>body{{font-family:system-ui;max-width:960px;margin:2em auto;padding:0 1em}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 8px}}</style></head><body>
<h1>Credit risk threshold report</h1>
<p>{m['data']['source']}. Scope: {m['data']['scope']}. Train {m['data']['n_train']:,}, calibration {m['data']['n_calib']:,}, test {m['data']['n_test']:,}.</p>
<p>Champion: <b>{ch['model']} with {ch['calibration']} calibration</b>. Test ROC AUC {s['roc_auc']:.3f}, PR AUC {s['pr_auc']:.3f}, Brier {s['brier']:.4f}.</p>
<p>Threshold chosen on 2014 loans: <b>{t['chosen_on_calib_year']:.3f}</b> (break even under stated assumptions {t['theoretical_break_even']:.3f}).
On 2015 loans it approves {t['test_at_chosen']['approval_rate']:.1%} with a {t['test_at_chosen']['default_rate_approved']:.1%} default rate, versus {t['test_approve_all']['default_rate_approved']:.1%} if everyone is approved.</p>
<p>Assumptions: LGD {m['assumptions']['lgd']}, good loan margin {m['assumptions']['good_margin']}. {m['assumptions']['note']}</p>
<h2>Models</h2>{pd.DataFrame(rows).to_html(index=False)}
<h2>Charts</h2>{_img(reports/'figures'/'calibration_curve.png')}{_img(reports/'figures'/'cost_vs_threshold.png')}
<h2>LGD sensitivity</h2>{pd.DataFrame(m['lgd_sensitivity']).round(3).to_html(index=False)}
<h2>Slices by grade</h2>{pd.DataFrame(m['slices']['grade']).round(3).to_html(index=False)}
<h2>Slices by purpose</h2>{pd.DataFrame(m['slices']['purpose']).round(3).to_html(index=False)}
</body></html>"""
    (reports / "report.html").write_text(html)
    print("wrote", reports / "report.html")


if __name__ == "__main__":
    import sys
    main(C.REPORTS_DIR / "fixture" if "--fixture" in sys.argv else C.REPORTS_DIR)
