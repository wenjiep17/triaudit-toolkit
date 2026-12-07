"""Local accounting and digital-document input adapters."""
from collections.abc import Mapping
import math


def accounting_ratios(current: Mapping, previous: Mapping) -> dict:
    """Calculate selected ratios from comparable annual statement line items.

    Amounts must use consistent currency units and accounting definitions.
    Missing inputs and zero denominators return None rather than fabricated values.
    TATA uses a cash-flow-based total accrual proxy (net income minus operating
    cash flow), not the original balance-sheet Beneish construction.
    """
    def get(d, k):
        v = d.get(k)
        return float(v) if v is not None and math.isfinite(float(v)) else None

    def ratio(a, b):
        return None if a is None or b is None or abs(b) < 1e-12 else a / b

    def sub(a, b):
        return None if a is None or b is None else a - b

    def add(a, b):
        return None if a is None or b is None else a + b

    def gross_margin(d):
        rev = get(d, 'revenue')
        return ratio(sub(rev, get(d, 'cost_of_sales')), rev)

    def asset_quality(d):
        assets = get(d, 'total_assets')
        return ratio(sub(assets, add(get(d, 'current_assets'), get(d, 'net_ppe'))), assets)

    def depreciation_rate(d):
        dep = get(d, 'depreciation')
        return ratio(dep, add(dep, get(d, 'net_ppe')))

    def relative(name):
        return ratio(get(current, name), get(previous, name))

    def index(numerator, denominator):
        return ratio(ratio(get(current, numerator), get(current, denominator)),
                     ratio(get(previous, numerator), get(previous, denominator)))

    assets = get(current, 'total_assets')
    return {
        'DSRI': index('receivables', 'revenue'),
        'GMI': ratio(gross_margin(previous), gross_margin(current)),
        'AQI': ratio(asset_quality(current), asset_quality(previous)),
        'SGI': relative('revenue'),
        'DEPI': ratio(depreciation_rate(previous), depreciation_rate(current)),
        'SGAI': index('selling_general_admin', 'revenue'),
        'LVGI': index('total_debt', 'total_assets'),
        'TATA': ratio(sub(get(current, 'net_income'), get(current, 'operating_cash_flow')), assets),
        'ROA': ratio(get(current, 'net_income'), assets),
        'cash_flow_to_assets': ratio(get(current, 'operating_cash_flow'), assets),
        'debt_to_assets': ratio(get(current, 'total_debt'), assets),
        'gross_margin': gross_margin(current),
        'current_ratio': ratio(get(current, 'current_assets'), get(current, 'current_liabilities')),
        'operating_margin': ratio(get(current, 'operating_income'), get(current, 'revenue')),
        'related_party_share': ratio(get(current, 'related_party_revenue'), get(current, 'revenue')),
        'fair_value_level3_share': ratio(get(current, 'level3_assets'), get(current, 'fair_value_assets')),
    }


def extract_pdf(path, anchors: Mapping[str, str], page_kinds=None):
    """Extract text and named phrase boxes from a local, digitally born PDF.

    The first exact case-insensitive match on each page is used per anchor.
    `page_kinds` maps zero-based page indices to stable semantic page types.
    Scans with no extractable text return empty boxes; this is not OCR.
    """
    try:
        import pdfplumber
    except ImportError as exc:
        raise ImportError('Install triaudit-toolkit[pdf] for digital PDF extraction') from exc
    if not anchors or any(not isinstance(v, str) or not v.strip() for v in anchors.values()):
        raise ValueError('Provide nonempty anchor phrases')
    page_kinds = page_kinds or {}
    texts, pages = [], []
    with pdfplumber.open(path) as doc:
        for i, page in enumerate(doc.pages):
            text = page.extract_text() or ''
            texts.append(text)
            boxes = {}
            for key, phrase in anchors.items():
                matches = page.search(phrase, regex=False, case=False, return_chars=False)
                if matches:
                    m = matches[0]
                    # Coordinates are relative to the page bounding box.
                    x0, top, _, _ = page.bbox
                    vals = [(m['x0']-x0)/page.width, (m['top']-top)/page.height,
                            (m['x1']-x0)/page.width, (m['bottom']-top)/page.height]
                    boxes[key] = [max(0., min(1., float(v))) for v in vals]
            pages.append({'kind':page_kinds.get(i, f'page-{i}'), 'boxes':boxes,
                          'quality':1. if text.strip() else 0.})
    return {'text':'\n\n'.join(texts), 'pages':pages}
