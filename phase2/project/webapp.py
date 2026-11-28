"""webapp.py - a small web page that calls the cart-conversion endpoint.

    cd phase2/project && python3 -m uvicorn webapp:app --host 0.0.0.0 --port 8080
    then open http://<VM public IP>:8080

Adapted from DSAI3202 Lab-10 project/webapp.py (step 3.5). Kept: the browser never sees the key - it sends the
form to THIS server, which adds the key and calls the endpoint (Lecture 10, slides 10-11); empty or wrong values
go to the endpoint so score.py's own checks answer; the answering model and deployment are shown; every
prediction is logged. Changed (# P2): the 17 cart features, grouped (cart / session / shopper / product); a
category picker; empty rate fields are sent as null (allowed by the contract); "Fill with a real test cart"
uses the 500 fixed test rows; refused input arrives as HTTP 424 from the gateway and is shown as the endpoint's
error; evidence goes to evidence/phase2/deployment/webapp.json.

Pages:  /          the form, filled with a real test cart
        /predict   send the form to the endpoint and show the answer
        /sample    another real cart from the untouched test days (25-30 Nov)
        /health    {"ok": true}
"""
import html
import json
import random
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse

from p2_common import EVIDENCE, Endpoint, load_fixed_inputs

ROWS = load_fixed_inputs()["data"]                 # 500 real carts from the test days, written by the job
DEFAULTS = ROWS[0]
GROUPS = [   # P2: (heading, [(field, label, hint)])
    ("The cart", [
        ("price", "Product price in USD", "For example 163.17."),
        ("category_l1", "Top-level category", "Pick one; a category the model never saw is accepted too."),
        ("brand_known", "Brand known: 1 = yes, 0 = no", "0 when the product has no brand in the data."),
        ("hour_utc", "Hour of the cart in UTC, 0-23", "For example 17 for 17:00 UTC."),
    ]),
    ("This session, before the cart", [
        ("session_elapsed_sec", "Seconds since the session started", "0 if the cart is the first event."),
        ("session_views_before", "Product views earlier in the session", "Any products."),
        ("session_same_product_views_before", "Views of THIS product earlier in the session", ""),
        ("session_carts_before", "Other products carted earlier in the session", ""),
    ]),
    ("The shopper, before this session", [
        ("user_prior_events", "Earlier views, carts and purchases", "0 for a first-time shopper."),
        ("user_prior_sessions", "Earlier sessions", ""),
        ("user_prior_carts", "Earlier carts", ""),
        ("user_prior_purchases", "Earlier purchases", ""),
        ("user_prior_purchase_per_cart", "Earlier purchases per earlier cart", "Leave EMPTY if there was no earlier cart."),
        ("user_days_since_first_seen", "Days since first seen", "For example 2.28."),
    ]),
    ("The product, before this cart (all shoppers)", [
        ("product_prior_carts", "Earlier carts of this product", ""),
        ("product_prior_purchases", "Earlier purchases of this product", ""),
        ("product_prior_conv_rate", "Earlier purchases per earlier cart", "Leave EMPTY if the product was never carted."),
    ]),
]
FIELDS = [f for _, g in GROUPS for f, _, _ in g]
NULLABLE = {"user_prior_purchase_per_cart", "product_prior_conv_rate"}
CATEGORIES = sorted({r["category_l1"] for r in ROWS} | {"unknown"})
STATS_FILE = EVIDENCE / "webapp.json"

endpoint = Endpoint()
stats = json.loads(STATS_FILE.read_text()) if STATS_FILE.exists() else {"predictions": 0, "refused": 0, "served_by": {}}
app = FastAPI(title="Cart conversion")

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Will this cart be bought?</title>
<style>
 body{{font:16px/1.5 system-ui,sans-serif;color:#1b2333;background:#f4f7fb;margin:0}}
 main{{max-width:900px;margin:auto;padding:26px 18px}} h1{{font-size:28px;margin:0 0 4px;color:#13294b}}
 h2{{font-size:17px;margin:18px 0 4px;color:#13294b}} .muted{{color:#5b6474;font-size:15px}}
 form{{background:#fff;border:1px solid #d5deea;border-radius:12px;padding:6px 20px 18px}}
 .grid{{display:grid;grid-template-columns:1fr 1fr;gap:4px 18px}} @media(max-width:640px){{.grid{{grid-template-columns:1fr}}}}
 label{{display:block;font-weight:600;font-size:14px;margin:10px 0 3px}} .hint{{color:#5b6474;font-size:12.5px;margin:2px 0 0}}
 input,select{{width:100%;padding:8px;border:1px solid #9fb2c8;border-radius:6px;font:15px system-ui;box-sizing:border-box;background:#fff}}
 .row{{display:flex;gap:10px;margin-top:18px;flex-wrap:wrap}} button,a.btn{{border:1px solid #257de0;border-radius:6px;padding:10px 16px;font:600 15px system-ui;cursor:pointer;text-decoration:none}}
 button{{background:#257de0;color:#fff}} a.btn{{background:#fff;color:#257de0}}
 .card{{margin:16px 0;padding:16px 20px;border-radius:12px;background:#fff;border:1px solid #d5deea}}
 .yes{{background:#e6f7f2;border-color:#00b894}} .no{{background:#fdeee6;border-color:#f47230}} .error{{background:#fff7e0;border-color:#f2a600}}
 .big{{font-size:26px;font-weight:700}} .bar{{height:12px;border-radius:6px;background:#e5e8ee;position:relative;margin:10px 0 4px}}
 .fill{{height:12px;border-radius:6px;background:#257de0}} .tick{{position:absolute;top:-4px;width:2px;height:20px;background:#13294b}}
 code{{background:#eef3fa;padding:1px 5px;border-radius:4px}}
 .fname{{font:700 14px ui-monospace,Menlo,Consolas,monospace;color:#257de0}} .plain{{font-weight:400;color:#5b6474}}
</style></head><body><main>
<h1>Will this cart be bought?</h1>
<p class="muted">The model reads 17 numbers about a cart, its session, the shopper's history and the product's history
(computed features, as in <code>docs/Features.md</code>). This page sends them to the Azure ML endpoint; the key stays on this server.</p>
{note}{result}
<form action="/predict" method="get">{fields}
<div class="row"><button type="submit">Predict</button><a class="btn" href="/sample">Fill with another real test cart</a></div>
</form>
</main></body></html>"""


def field_html(f, label, hint, value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)                      # show 42, not 42.0
    v = "" if value is None else str(value)
    if f == "category_l1":
        opts = "".join(f'<option{" selected" if c == v else ""}>{html.escape(c)}</option>' for c in CATEGORIES)
        if v and v not in CATEGORIES:
            opts += f"<option selected>{html.escape(v)}</option>"
        box = f'<select id="{f}" name="{f}">{opts}</select>'
    else:
        box = f'<input id="{f}" name="{f}" value="{html.escape(v)}" placeholder="{"empty = null" if f in NULLABLE else ""}">'
    return (f'<div><label for="{f}"><span class="fname">{f}</span> <span class="plain">({html.escape(label)})</span></label>{box}'
            f'<p class="hint">{html.escape(hint)}</p></div>')


def page(values, note="", result=""):
    fields = "".join(f"<h2>{html.escape(h)}</h2><div class='grid'>" +
                     "".join(field_html(f, l, t, values.get(f)) for f, l, t in g) + "</div>" for h, g in GROUPS)
    return HTMLResponse(PAGE.format(note=note, result=result, fields=fields))


def value(field, text):
    """Numbers as numbers; empty rate fields as null; anything else as typed, so score.py's checks answer."""
    text = (text or "").strip()
    if field == "category_l1":
        return text
    if text == "" and field in NULLABLE:
        return None
    try:
        return float(text)
    except ValueError:
        return text


@app.get("/", response_class=HTMLResponse)
def form():
    return page(DEFAULTS, '<p class="card">Filled with a real cart from the untouched test days (25-30 Nov 2019). Press Predict, or change any value.</p>')


@app.get("/sample", response_class=HTMLResponse)
def sample():
    row = random.choice(ROWS)
    return page(row, f'<p class="card">Another real test cart (<code>{html.escape(str(row["id"]))}</code>). Press Predict.</p>')


@app.get("/predict", response_class=HTMLResponse)
def predict(request: Request):
    given = {f: request.query_params.get(f, "") for f in FIELDS}
    row = {f: value(f, given[f]) for f in FIELDS}
    try:
        status, body, served_by, ms = endpoint.post({"data": [dict(row, id="webapp")]})
    except Exception as e:  # noqa: BLE001 - network problems
        return page(given, result=f'<div class="card error"><b>No answer from the endpoint.</b> {html.escape(str(e))}</div>')
    if status != 200 or not isinstance(body, dict) or "error" in body:
        msg = body.get("error") if isinstance(body, dict) else str(body)[:300]
        extra = f" (HTTP {status}; score.py status {endpoint.model_status})" if endpoint.model_status else f" (HTTP {status})"
        stats["refused"] = stats.get("refused", 0) + 1
        STATS_FILE.write_text(json.dumps(stats, indent=2) + "\n")
        print(f"webapp: refused {msg} {extra}", flush=True)
        return page(given, result=f'<div class="card error"><b>The endpoint checked the input and refused it</b>{html.escape(extra)}:<br>{html.escape(str(msg))}</div>')
    p, label, thr = body["probabilities"][0], body["predictions"][0], body.get("threshold") or 0.0
    word, cls = ("Likely to be bought", "yes") if label == 1 else ("Unlikely to be bought", "no")
    stats["predictions"] += 1
    stats["served_by"][served_by or "?"] = stats["served_by"].get(served_by or "?", 0) + 1
    stats["last"] = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "input": row,
                     "probability": p, "prediction": label, "model": body.get("model"), "deployment": served_by, "ms": round(ms)}
    STATS_FILE.write_text(json.dumps(stats, indent=2) + "\n")
    print(f"webapp: p={p} pred={label} served_by={served_by or '?'} model={body.get('model')} {ms:.0f} ms", flush=True)
    bar = (f'<div class="bar"><div class="fill" style="width:{p * 100:.1f}%"></div>'
           f'<div class="tick" style="left:{thr * 100:.1f}%"></div></div>'
           f'<p class="hint">Bar = probability of purchase; the dark tick is the model&rsquo;s threshold ({thr:.3f}), chosen on validation.</p>')
    return page(given, result=f'<div class="card {cls}"><div class="big">{word}</div>'
                              f'Probability of purchase: <b>{p:.2f}</b>{bar}'
                              f'Answered by <b>{html.escape(str(body.get("model")))}</b>'
                              f'{f" (deployment <b>{html.escape(served_by)}</b>)" if served_by else ""} in {ms:.0f} ms.</div>')


@app.get("/health")
def health():
    return {"ok": True}
