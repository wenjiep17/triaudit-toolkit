"""Domain schemas and adapters for externally assembled records."""
FINANCE = ('DSRI','GMI','AQI','SGI','DEPI','SGAI','LVGI','TATA','ROA','working_capital_accruals','cash_flow_to_assets','receivable_growth','inventory_growth','debt_to_assets','gross_margin','revenue_growth','asset_growth','current_ratio','quick_ratio','operating_margin','accrual_quality','cash_conversion','interest_coverage','off_balance_exposure','related_party_share','fair_value_level3_share','valuation_uncertainty','impairment_rate')
DOMAINS={
 'finance':(FINANCE,('revenue','receivables','cash flow','valuation','liquidity'),('management expects','recognition assumptions','subject to review','operating conditions','reconciliation pending')),
 'insurance':(('claim_amount','deductible_ratio','repair_cost_ratio','prior_claims','coverage_ratio','days_to_report','invoice_gap','estimate_variance'),('claim','repair','coverage','estimate','invoice'),('adjuster noted','repair estimate','documentation pending','coverage reviewed','inspection recorded')),
 'aml':(('amount_ratio','counterparty_count','velocity','cash_share','round_amount_share','cross_border_share','invoice_gap','ownership_depth'),('transaction','counterparty','invoice','ownership','payment'),('customer stated','beneficial ownership','payment purpose','review pending','supporting documents')),
 'valuation':(('level3_share','nav_gap','model_sensitivity','discount_rate','liquidity_discount','comparable_gap','related_party_share','price_staleness'),('fair value','portfolio','discount','valuation','assumption'),('valuation committee','market inputs','model assumptions','independent review','sensitivity analysis')),
}


def edgar_join(filings, enforcement, as_of_year=None):
    """Join curated filing rows and enforcement events by CIK/fiscal year.

    Unmatched records are weak negatives, not verified clean filings. Caller must
    provide already parsed numeric/text/layout content and curated event years.
    """
    def key(r): return str(int(r['cik'])),int(r['fiscal_year'])
    events={key(e) for e in enforcement if as_of_year is None or int(e['release_year'])<=as_of_year}
    rows=[]
    for f in filings:
        k=key(f); row=dict(f); row['year']=int(f['fiscal_year']); row['label']=int(k in events); row['label_source']='AAER match' if row['label'] else 'unmatched (weak negative)'; rows.append(row)
    return rows


def beneish(ratios):
    """Classical eight-ratio M-score; ratios must be on their original scale."""
    weights={'DSRI':.920,'GMI':.528,'AQI':.404,'SGI':.892,'DEPI':.115,'SGAI':-.172,'TATA':4.679,'LVGI':-.327}
    return -4.84+sum(w*float(ratios[k]) for k,w in weights.items())
